"""测试滑窗的逐行 BKT 评分；只构造目标输出，避免重复历史的对象开销。"""

import csv
import json
from collections import Counter
from pathlib import Path

from experiments.metrics import BinaryMetrics
from src.knowledge.estimator import BKTParameters
from src.paths import DATASET_ROOT


def _posterior(prior: float, prediction: float, response: int,
               params: BKTParameters) -> float:
    if response == 1:
        if prediction == 0:
            raise ValueError("真实答对但模型预测概率为零")
        posterior = prior * (1 - params.slip) / prediction
    else:
        if prediction == 1:
            raise ValueError("真实答错但模型预测概率为零")
        posterior = prior * params.slip / (1 - prediction)
    return posterior + (1 - posterior) * params.transition


def score_window_csv(
    path: Path,
    prediction_path: Path,
    params: BKTParameters,
    *,
    level: str,
    max_rows: int | None = None,
) -> dict:
    """每个窗口独立；真实历史(mask=-1/0)更新，目标(mask=1)只评分。"""
    if level not in ("question", "kc"):
        raise ValueError("level 必须是 question 或 kc")
    if max_rows is not None and (type(max_rows) is not int or max_rows < 0):
        raise ValueError("max_rows 必须是非负整数或 None")
    source_file = Path(path).resolve().relative_to(DATASET_ROOT.resolve()).as_posix()
    required = {"fold", "uid", "questions", "concepts", "responses",
                "timestamps", "selectmasks"}
    if level == "kc":
        required.update(("is_repeat", "qidxs"))
    question_metrics = BinaryMetrics() if level == "question" else None
    kc_metrics = BinaryMetrics()
    window_counts = Counter()
    history_count = 0
    excluded_history_count = 0
    excluded_examples = []
    windows = 0
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = prediction_path.with_name(prediction_path.name + ".tmp")

    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as input_file, \
             temporary.open("w", encoding="utf-8") as output:
            reader = csv.DictReader(input_file)
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"测试窗口缺少字段: {sorted(missing)}")
            for row_idx, row in enumerate(reader):
                if max_rows is not None and row_idx >= max_rows:
                    break
                windows += 1
                if windows % 10_000 == 0:
                    print(f"{level} 测试已处理 {windows:,} 个窗口", flush=True)
                uid = int(row["uid"])
                fold = int(row["fold"])
                if uid < 0 or fold != -1:
                    raise ValueError(f"测试 CSV 数据行 {row_idx}: uid/fold 无效")
                window_index = window_counts[uid]
                window_counts[uid] += 1
                fields = ["questions", "concepts", "responses", "timestamps", "selectmasks"]
                if level == "kc":
                    fields += ["is_repeat", "qidxs"]
                seq = {field: row[field].split(",") for field in fields}
                lengths = {field: len(values) for field, values in seq.items()}
                if len(set(lengths.values())) != 1:
                    raise ValueError(f"测试 CSV 数据行 {row_idx}: 序列长度不一致 {lengths}")

                states: dict[int, float] = {}
                last_ts: dict[int, int] = {}
                # 只读取目标的题目/KC/时间等标识，不读取目标真实答案。
                # 对疑似同一交互的历史位置保守排除，避免目标答案通过历史更新泄漏。
                target_keys = set()
                target_kcs = set()
                for pos in range(lengths["questions"]):
                    if seq["selectmasks"][pos].strip() != "1" or seq["questions"][pos].strip() == "-1":
                        continue
                    if level == "question":
                        target_concepts = tuple(
                            int(x) for x in seq["concepts"][pos].strip().split("_")
                        )
                        target_kcs.update(target_concepts)
                        target_keys.add((
                            int(seq["questions"][pos].strip()),
                            target_concepts,
                            int(seq["timestamps"][pos].strip()),
                        ))
                    else:
                        target_kcs.add(int(seq["concepts"][pos].strip()))
                        target_keys.add(int(seq["qidxs"][pos].strip()))
                for pos in range(lengths["questions"]):
                    qid = int(seq["questions"][pos].strip())
                    mask = int(seq["selectmasks"][pos].strip())
                    if mask not in (-1, 0, 1):
                        raise ValueError(f"测试 CSV 数据行 {row_idx} 位置 {pos}: 掩码无效")
                    if qid == -1:
                        if mask == 1:
                            raise ValueError("填充位置不能是预测目标")
                        continue
                    if qid < 0:
                        raise ValueError("有效题目 ID 不能为负数")
                    response = int(seq["responses"][pos].strip())
                    timestamp = int(seq["timestamps"][pos].strip())
                    if response not in (0, 1) or timestamp <= 0:
                        raise ValueError(f"测试 CSV 数据行 {row_idx} 位置 {pos}: 作答或时间戳无效")

                    if level == "question":
                        kcs = tuple(int(x) for x in seq["concepts"][pos].strip().split("_"))
                        if not kcs or any(kc < 0 for kc in kcs) or len(set(kcs)) != len(kcs):
                            raise ValueError("题目知识点无效或重复")
                        question_key = (qid, kcs, timestamp)
                    else:
                        kcs = (int(seq["concepts"][pos].strip()),)
                        is_repeat = int(seq["is_repeat"][pos].strip())
                        if kcs[0] < 0 or is_repeat not in (0, 1):
                            raise ValueError("KC 或 is_repeat 无效")
                        question_key = int(seq["qidxs"][pos].strip())

                    priors = [states.get(kc, params.initial_mastery) for kc in kcs]
                    predictions = [
                        prior * (1 - params.slip) + (1 - prior) * params.guess
                        for prior in priors
                    ]
                    if mask in (-1, 0):
                        history_count += 1
                        if question_key in target_keys:
                            excluded_history_count += 1
                            if len(excluded_examples) < 10:
                                excluded_examples.append({
                                    "student_id": uid,
                                    "source_row": row_idx,
                                    "window_index": window_index,
                                    "position": pos,
                                    "question_id": qid,
                                    "match_key": repr(question_key),
                                })
                            continue
                        # 先算全题事前预测，然后才用允许的历史答案更新。
                        for kc, prior, probability in zip(kcs, priors, predictions):
                            if kc not in target_kcs:
                                continue  # BKT 按 KC 独立，其他 KC 历史不影响本窗目标。
                            if timestamp < last_ts.get(kc, timestamp):
                                raise ValueError("窗口内同 KC 时间倒序")
                            states[kc] = _posterior(prior, probability, response, params)
                            last_ts[kc] = timestamp
                        continue

                    # 当前窗口的目标答案只用于评分和可复核预测文件，不进入 states。
                    for probability in predictions:
                        kc_metrics.add(probability, response)
                    if level == "question":
                        q_probability = sum(predictions) / len(predictions)
                        question_metrics.add(q_probability, response)
                        record = {
                            "protocol": "window_level_sealed",
                            "event_id": f"xes3g5m:{source_file}:{row_idx}:{pos}",
                            "student_id": uid,
                            "question_id": qid,
                            "predicted_probability": q_probability,
                            "actual_response": response,
                            "kc_predictions": [
                                {"knowledge_point_id": kc, "predicted_probability": probability,
                                 "mastery_before": prior}
                                for kc, prior, probability in zip(kcs, priors, predictions)
                            ],
                            "fold": fold,
                            "selectmask": mask,
                            "position_role": "target",
                            "source_file": source_file,
                            "source_row": row_idx,
                            "window_index": window_index,
                            "position": pos,
                        }
                    else:
                        record = {
                            "protocol": "window_level_sealed",
                            "granularity": "kc_native",
                            "student_id": uid,
                            "question_id": qid,
                            "knowledge_point_id": kcs[0],
                            "predicted_probability": predictions[0],
                            "actual_response": response,
                            "is_repeat": is_repeat,
                            "fold": fold,
                            "selectmask": mask,
                            "position_role": "target",
                            "source_file": source_file,
                            "source_row": row_idx,
                            "window_index": window_index,
                            "position": pos,
                            "qidx": question_key,
                        }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(prediction_path)
    report = {
        "protocol": "window_level_sealed",
        "source_file": str(path),
        "window_count": windows,
        "history_position_count": history_count,
        "excluded_history_same_target_key_count": excluded_history_count,
        "excluded_history_examples": excluded_examples,
        "note": (
            "每个窗口独立，mask=-1/0 的真实历史可更新，当前窗口 mask=1 目标只评分。"
            "疑似与当前目标同一交互的历史位置按题目/KC/时间或原生qidx排除，"
            "判定不使用目标答案。"
            "目标在后续窗口可能成为允许的历史；不可与 pyKT 逐题协议直接比较。"
        ),
    }
    if level == "question":
        report["question"] = question_metrics.summarize()
        report["kc_from_question"] = kc_metrics.summarize()
    else:
        report["kc_native"] = kc_metrics.summarize()
    return report
