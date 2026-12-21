"""独立测试的窗口级封存对照：同窗历史可更新，目标只预测和评分。"""

import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

from experiments.evidence_study import C11, OUTPUT, TEST_WINDOW
from src.evidence.evaluator import RULE_VERSION
from experiments.metrics import BinaryMetrics
from experiments.window_scorer import _posterior


MODES = ("bkt", "logged_w1", "per_kc", "whole_question")


def run_test(output: Path, max_rows: int | None = None) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {mode: {"question": BinaryMetrics(), "kc": BinaryMetrics()} for mode in MODES}
    history_count = 0
    excluded_count = 0
    target_count = 0
    deferred_kc = Counter()
    deferred_question = Counter()
    windows = 0
    prediction_path = output / "test_predictions.jsonl"
    temporary = prediction_path.with_name(prediction_path.name + ".tmp")
    try:
        with TEST_WINDOW.open("r", encoding="utf-8-sig", newline="") as source, temporary.open("w", encoding="utf-8") as destination:
            reader = csv.DictReader(source)
            required = {"fold", "uid", "questions", "concepts", "responses", "timestamps", "selectmasks"}
            if required - set(reader.fieldnames or ()):
                raise ValueError("测试窗口缺少必要字段")
            for row_idx, row in enumerate(reader):
                if max_rows is not None and row_idx >= max_rows:
                    break
                if int(row["fold"]) != -1:
                    raise ValueError("测试集 fold 须为 -1")
                windows += 1
                if windows % 10_000 == 0:
                    print(f"证据方法测试窗口 {windows:,}", flush=True)
                uid = int(row["uid"])
                fields = ("questions", "concepts", "responses", "timestamps", "selectmasks")
                seq = {field: row[field].split(",") for field in fields}
                if len({len(values) for values in seq.values()}) != 1:
                    raise ValueError(f"数据行 {row_idx} 序列长度不一致")
                target_keys = set()
                for pos, mask in enumerate(seq["selectmasks"]):
                    if mask.strip() == "1" and seq["questions"][pos].strip() != "-1":
                        target_keys.add((int(seq["questions"][pos]),
                                         tuple(int(kc) for kc in seq["concepts"][pos].split("_")),
                                         int(seq["timestamps"][pos])))
                states = {mode: {} for mode in ("bkt", "per_kc", "whole_question")}
                raw_history = defaultdict(lambda: deque(maxlen=2))
                active_reference = {}
                for pos in range(len(seq["questions"])):
                    mask = int(seq["selectmasks"][pos])
                    qid = int(seq["questions"][pos])
                    if qid == -1:
                        continue
                    if mask not in (-1, 0, 1):
                        raise ValueError("无效 selectmask")
                    kcs = tuple(int(kc) for kc in seq["concepts"][pos].split("_"))
                    response = int(seq["responses"][pos])
                    timestamp = int(seq["timestamps"][pos])
                    if not kcs or len(set(kcs)) != len(kcs) or response not in (0, 1) or timestamp <= 0:
                        raise ValueError(f"数据行 {row_idx} 位置 {pos} 无效")
                    key = (qid, kcs, timestamp)
                    predictions = {
                        mode: tuple((prior := states[mode].get(kc, C11.initial_mastery)) *
                                    (1 - C11.slip) + (1 - prior) * C11.guess for kc in kcs)
                        for mode in states
                    }
                    if mask in (-1, 0):
                        history_count += 1
                        if key in target_keys:
                            excluded_count += 1
                            continue
                        phases = []
                        for kc in kcs:
                            recent = raw_history[kc]
                            reference = active_reference.get(kc)
                            if reference is not None:
                                if response != reference:
                                    phase, weight = "sustained", 1
                                else:
                                    phase, weight = "return", 1
                            elif len(recent) == 2 and recent[0] == recent[1] and response != recent[1]:
                                phase, weight = "first", 0
                            else:
                                phase, weight = "ordinary", 1
                            phases.append((kc, phase, weight))
                        whole_defer = any(phase == "first" for _, phase, _ in phases)
                        deferred_question["per_kc"] += any(weight == 0 for _, _, weight in phases)
                        deferred_question["whole_question"] += whole_defer
                        for kc, phase, weight in phases:
                            prior = states["bkt"].get(kc, C11.initial_mastery)
                            p = prior * (1 - C11.slip) + (1 - prior) * C11.guess
                            states["bkt"][kc] = _posterior(prior, p, response, C11)
                            if weight:
                                prior = states["per_kc"].get(kc, C11.initial_mastery)
                                p = prior * (1 - C11.slip) + (1 - prior) * C11.guess
                                states["per_kc"][kc] = _posterior(prior, p, response, C11)
                            else:
                                deferred_kc["per_kc"] += 1
                            if not whole_defer:
                                prior = states["whole_question"].get(kc, C11.initial_mastery)
                                p = prior * (1 - C11.slip) + (1 - prior) * C11.guess
                                states["whole_question"][kc] = _posterior(prior, p, response, C11)
                            else:
                                deferred_kc["whole_question"] += 1
                            # 暂缓也写原始答案历史。当前窗口目标答案永不进入此路径。
                            if phase == "first":
                                active_reference[kc] = raw_history[kc][-1]
                            elif phase == "return":
                                active_reference.pop(kc, None)
                            raw_history[kc].append(response)
                        continue

                    target_count += 1
                    predictions["logged_w1"] = predictions["bkt"]
                    for mode in MODES:
                        values = predictions[mode]
                        metrics[mode]["question"].add(sum(values) / len(values), response)
                        for probability in values:
                            metrics[mode]["kc"].add(probability, response)
                    destination.write(json.dumps({
                        "event_id": f"xes3g5m:question_level/{TEST_WINDOW.name}:{row_idx}:{pos}",
                        "student_id": uid, "question_id": qid, "knowledge_point_ids": kcs,
                        "correct": response, "timestamp_ms": timestamp,
                        "fold": -1, "selectmask": 1, "source_file": str(TEST_WINDOW),
                        "source_row": row_idx, "position": pos,
                        "predictions": {mode: sum(predictions[mode]) / len(kcs) for mode in MODES},
                        "kc_predictions": {mode: predictions[mode] for mode in MODES},
                    }, ensure_ascii=False) + "\n")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(prediction_path)
    report = {
        "protocol": "window_level_sealed", "rule_version": RULE_VERSION,
        "source_file": str(TEST_WINDOW),
        "window_count": windows, "history_positions": history_count,
        "excluded_same_target_history": excluded_count, "target_positions": target_count,
        "deferred_kc_history": dict(deferred_kc),
        "deferred_question_history": dict(deferred_question),
        "methods": {mode: {"question": metrics[mode]["question"].summarize(),
                           "kc_from_question": metrics[mode]["kc"].summarize()}
                    for mode in MODES},
        "note": "每窗重置；仅历史更新，目标仅评分；不跨测试窗口累积冲突历史。原生 KC 单独评价。",
        "prediction_file": str(prediction_path),
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "test")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    report = run_test(args.output, args.max_rows)
    print(json.dumps({"windows": report["window_count"], "targets": report["target_positions"],
                      "brier": {k: v["question"]["brier"] for k, v in report["methods"].items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
