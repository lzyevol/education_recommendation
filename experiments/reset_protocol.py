"""Student-filterable window replay and synthesized sliding-sequence BKT.

Run ``python -m experiments.reset_protocol --regression`` for the frozen
engineering comparison. Test labels are read only for that comparison.
"""

import argparse
import csv
import json
import time
from collections import deque
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping

from experiments.window_scorer import _posterior
from src.data.learning_event import LearningEvent
from src.data.xes_loader import iter_xes_events
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT


@dataclass(frozen=True)
class Window:
    source_row: int
    student_id: int
    fold: int
    events: tuple[LearningEvent, ...]


def load_windows(
    path: Path, student_ids: set[int] | None = None,
    folds: set[int] | None = None, max_rows: int | None = None,
) -> Iterator[Window]:
    """Stream CSV windows; max_rows counts physical CSV rows before filtering."""
    events = iter_xes_events(Path(path), max_rows=max_rows,
                             student_ids=student_ids, folds=folds)
    for source_row, group in groupby(events, key=lambda event: event.source_row):
        window_events = tuple(group)
        if window_events:
            first = window_events[0]
            yield Window(source_row, first.student_id, first.fold, window_events)


def _key(event: LearningEvent) -> tuple[int, tuple[int, ...], int]:
    # Keep KC order exactly as evidence_test.py does, rather than sorting it.
    return event.question_id, event.knowledge_point_ids, event.timestamp_ms


def _initial(kc: int, params: BKTParameters,
             prior: Mapping[int, float] | Callable[[int], float] | None) -> float:
    value = (params.initial_mastery if prior is None else
             prior(kc) if callable(prior) else prior.get(kc, params.initial_mastery))
    if not 0 <= value <= 1:
        raise ValueError(f"invalid prior for KC {kc}: {value}")
    return value


def evaluate(
    windows: Iterable[Window], params: BKTParameters,
    prior: Mapping[int, float] | Callable[[int], float] | None = None,
) -> Iterator[dict]:
    """Yield target predictions; target answers never update the window state."""
    for window in windows:
        states: dict[int, float] = {}
        target_keys = {_key(event) for event in window.events if event.selectmask == 1}
        for event in window.events:
            if event.selectmask not in (-1, 0, 1):
                raise ValueError(f"invalid selectmask at {event.event_id}")
            kcs = event.knowledge_point_ids
            # Predict the complete question before changing any KC state.
            values = tuple(
                (mastery := states.get(kc, _initial(kc, params, prior))) *
                (1 - params.slip) + (1 - mastery) * params.guess
                for kc in kcs
            )
            if event.selectmask in (-1, 0):
                if _key(event) in target_keys:
                    continue
                for kc, probability in zip(kcs, values):
                    mastery = states.get(kc, _initial(kc, params, prior))
                    states[kc] = _posterior(mastery, probability, event.correct, params)
                continue
            yield {
                "event_id": event.event_id,
                "student_id": event.student_id,
                "question_id": event.question_id,
                "knowledge_point_ids": kcs,
                "correct": event.correct,
                "fold": event.fold,
                "source_row": event.source_row,
                "position": event.position,
                "prediction": sum(values) / len(values),
                "kc_predictions": values,
            }


def run_regression(max_rows: int = 2000) -> dict:
    """Compare only the frozen C11 test predictions, without fitting or scoring."""
    from experiments.evidence_study import C11, TEST_WINDOW

    reference = PROJECT_ROOT / "experiments/results/evidence_v1/test/test_predictions.jsonl"
    windows = load_windows(TEST_WINDOW, max_rows=max_rows)
    predictions = evaluate(windows, C11)
    target_count = 0
    max_difference = 0.0
    first_difference = None
    with reference.open("r", encoding="utf-8") as source:
        for actual in predictions:
            line = source.readline()
            if not line:
                first_difference = {"index": target_count, "reason": "reference ended early"}
                break
            expected = json.loads(line)
            identity = ("event_id", "student_id", "question_id", "correct",
                        "fold", "source_row", "position")
            for field in identity:
                if actual[field] != expected[field]:
                    first_difference = {"index": target_count, "event_id": actual["event_id"],
                                        "field": field, "actual": actual[field],
                                        "expected": expected[field]}
                    break
            if first_difference is None and list(actual["knowledge_point_ids"]) != expected["knowledge_point_ids"]:
                first_difference = {"index": target_count, "event_id": actual["event_id"],
                                    "field": "knowledge_point_ids"}
            if first_difference is not None:
                break
            pairs = [("question", actual["prediction"], expected["predictions"]["bkt"])]
            pairs += [(f"kc[{i}]", a, b) for i, (a, b) in enumerate(
                zip(actual["kc_predictions"], expected["kc_predictions"]["bkt"]))]
            if len(actual["kc_predictions"]) != len(expected["kc_predictions"]["bkt"]):
                first_difference = {"index": target_count, "event_id": actual["event_id"],
                                    "field": "kc_count"}
                break
            for field, a, b in pairs:
                difference = abs(a - b)
                max_difference = max(max_difference, difference)
                if difference > 1e-12:
                    first_difference = {"index": target_count, "event_id": actual["event_id"],
                                        "field": field, "actual": a, "expected": b,
                                        "absolute_difference": difference}
                    break
            target_count += 1
            if first_difference is not None:
                break
        if first_difference is None:
            next_line = source.readline()
            if next_line and json.loads(next_line)["source_row"] < max_rows:
                first_difference = {"index": target_count, "reason": "replay ended before reference prefix"}
    result = {
        "protocol": "window_level_sealed", "source_file": str(TEST_WINDOW),
        "reference_file": str(reference), "max_rows": max_rows,
        "parameter_set": "C11", "target_count_compared": target_count,
        "max_absolute_probability_difference": max_difference,
        "tolerance": 1e-12, "first_difference": first_difference,
        "passed": first_difference is None,
    }
    output = PROJECT_ROOT / "experiments/results/reset_protocol_regression.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if output.exists():
        if output.read_text(encoding="utf-8") != serialized:
            raise ValueError("frozen regression report differs; existing result preserved")
    else:
        output.write_text(serialized, encoding="utf-8")
    return result


@dataclass(frozen=True)
class Interaction:
    event_id: str
    student_id: int
    question_id: int
    kcs: tuple[int, ...]
    correct: int
    timestamp: int

    @property
    def key(self) -> tuple[int, tuple[int, ...], int]:
        return self.question_id, self.kcs, self.timestamp


def stream_interactions(path: Path, *, test_windows: bool,
                        audit: dict | None = None,
                        student_ids: set[int] | None = None) -> Iterator[Interaction]:
    """Unroll each student once; validate every test window while streaming."""
    fields = ("questions", "concepts", "responses", "timestamps", "selectmasks")
    previous = None
    previous_uid = None
    seen_students = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if {"fold", "uid", *fields} - set(reader.fieldnames or ()):
            raise ValueError("missing question window fields")
        for row_idx, row in enumerate(reader):
            fold = int(row["fold"])
            if (test_windows and fold != -1) or (not test_windows and fold not in range(4)):
                continue
            uid = int(row["uid"])
            if student_ids is not None and uid not in student_ids:
                continue
            if uid != previous_uid:
                if uid in seen_students:
                    raise ValueError(f"student {uid} is not contiguous")
                seen_students.add(uid)
                previous = None
                previous_uid = uid
            seq = {name: row[name].split(",") for name in fields}
            if len({len(part) for part in seq.values()}) != 1:
                raise ValueError(f"row {row_idx}: unequal field lengths")
            if audit is not None:
                audit["windows_checked"] += 1
                audit["students_checked"] = len(seen_students)
            if test_windows:
                if len(seq["questions"]) != 200:
                    raise ValueError(f"test row {row_idx}: expected 200 positions")
                expected_masks = (["1"] * 200 if previous is None else ["-1"] * 199 + ["1"])
                if seq["selectmasks"] != expected_masks:
                    raise ValueError(f"test row {row_idx}: mask mismatch")
                if previous is not None:
                    for field in fields[:4]:
                        if seq[field][:-1] != previous[field][1:]:
                            raise ValueError(f"test row {row_idx}: sliding {field} mismatch")
                positions = range(200) if previous is None else (199,)
                previous = seq
            else:
                positions = range(len(seq["questions"]))
            for pos in positions:
                qid = int(seq["questions"][pos])
                if qid == -1:
                    if test_windows:
                        raise ValueError(f"test row {row_idx}:{pos}: target padding")
                    continue
                if not test_windows and seq["selectmasks"][pos].strip() != "1":
                    raise ValueError(f"development row {row_idx}:{pos}: unexpected mask")
                yield Interaction(
                    f"xes3g5m:question_level/{Path(path).name}:{row_idx}:{pos}", uid,
                    qid, tuple(int(kc) for kc in seq["concepts"][pos].split("_")),
                    int(seq["responses"][pos]), int(seq["timestamps"][pos]),
                )


def score_sequence(interactions: Iterable[Interaction], params: BKTParameters,
                   *, history_mode: str = "capped",
                   prior: Mapping[int, float] | Callable[[int], float] | None = None) -> Iterator[dict]:
    """Score one interaction at a time, replaying only relevant KC history."""
    if history_mode not in ("capped", "full"):
        raise ValueError("history_mode must be capped or full")
    uid = None
    position = 0
    histories: dict[int, deque | list] = {}
    recent_keys: dict[int, tuple[int, tuple[int, ...], int]] = {}
    recent_positions: deque[int] = deque()
    all_keys: list[tuple[int, tuple[int, ...], int]] = []
    full_states: dict[int, float] = {}
    for event in interactions:
        if event.student_id != uid:
            uid = event.student_id
            position = 0
            histories = {}
            recent_keys = {}
            recent_positions = deque()
            all_keys = []
            full_states = {}
        key = event.key
        values = []
        eligible_counts = []
        if history_mode == "capped":
            cutoff = position - 199
            while recent_positions and recent_positions[0] < cutoff:
                recent_keys.pop(recent_positions.popleft())
        for kc in event.kcs:
            initial = _initial(kc, params, prior)
            mastery = initial
            eligible = 0
            if position >= 200:
                if history_mode == "capped":
                    past = histories.setdefault(kc, deque())
                    while past and past[0][0] < cutoff:
                        past.popleft()
                    for old_position, answer in past:
                        if recent_keys[old_position] == key:
                            continue
                        prediction = mastery * (1 - params.slip) + (1 - mastery) * params.guess
                        mastery = _posterior(mastery, prediction, answer, params)
                        eligible += 1
                else:
                    past = histories.get(kc, ())
                    if any(all_keys[old_position] == key for old_position, _ in past):
                        for old_position, answer in past:
                            if all_keys[old_position] == key:
                                continue
                            prediction = mastery * (1 - params.slip) + (1 - mastery) * params.guess
                            mastery = _posterior(mastery, prediction, answer, params)
                            eligible += 1
                    else:
                        mastery = full_states.get(kc, initial)
                        eligible = len(past)
            values.append(mastery * (1 - params.slip) + (1 - mastery) * params.guess)
            eligible_counts.append(eligible)
        result = {
            "event_id": event.event_id, "student_id": uid,
            "question_id": event.question_id, "knowledge_point_ids": event.kcs,
            "correct": event.correct, "sequence_position": position,
            "structural_cold": position < 200,
            "min_history": min(eligible_counts),
            "kc_history_counts": tuple(eligible_counts),
            "prediction": sum(values) / len(values), "kc_predictions": tuple(values),
        }
        yield result
        # A target is not a history update for its own score, but becomes a
        # genuine past interaction when the next sliding target is scored.
        if history_mode == "capped":
            recent_keys[position] = key
            recent_positions.append(position)
            for kc in event.kcs:
                histories.setdefault(kc, deque()).append((position, event.correct))
        else:
            all_keys.append(key)
            for kc, probability in zip(event.kcs, values):
                old = full_states.get(kc, _initial(kc, params, prior))
                old_prediction = old * (1 - params.slip) + (1 - old) * params.guess
                full_states[kc] = _posterior(old, old_prediction, event.correct, params)
                histories.setdefault(kc, []).append((position, event.correct))
        position += 1


def _fresh_summary() -> dict:
    return {"targets": 0, "structural_cold": 0, "with_history_window": 0,
            "structural_cold_brier_sum": 0.0,
            "min_history_zero": {"n": 0, "brier_sum": 0.0},
            "single_kc_no_history": {"n": 0, "correct": 0, "brier_sum": 0.0,
                                     "max_cold_probability_difference": 0.0}}


def _accumulate(summary: dict, row: dict, cold_probability: float) -> None:
    summary["targets"] += 1
    summary["structural_cold" if row["structural_cold"] else "with_history_window"] += 1
    loss = (row["prediction"] - row["correct"]) ** 2
    if row["structural_cold"]:
        summary["structural_cold_brier_sum"] += loss
    if row["min_history"] == 0:
        bucket = summary["min_history_zero"]
        bucket["n"] += 1
        bucket["brier_sum"] += loss
        if len(row["knowledge_point_ids"]) == 1:
            single = summary["single_kc_no_history"]
            single["n"] += 1
            single["correct"] += row["correct"]
            single["max_cold_probability_difference"] = max(
                single["max_cold_probability_difference"],
                abs(row["prediction"] - cold_probability),
            )


def _finalize_summary(summary: dict, cold_probability: float) -> dict:
    summary["structural_cold_brier"] = (
        summary.pop("structural_cold_brier_sum") / summary["structural_cold"])
    bucket = summary["min_history_zero"]
    bucket["brier"] = bucket.pop("brier_sum") / bucket["n"]
    single = summary["single_kc_no_history"]
    q = single["correct"] / single["n"]
    single["observed_correct_rate"] = q
    single["prediction_constant"] = cold_probability
    single.pop("brier_sum")
    # For a verified constant predictor, use class counts rather than
    # summing millions of floating-point losses in input order.
    single["brier"] = (single["correct"] * (1 - cold_probability) ** 2 +
                       (single["n"] - single["correct"]) * cold_probability ** 2) / single["n"]
    single["brier_identity"] = q * (1 - q) + (cold_probability - q) ** 2
    single["identity_difference"] = abs(single["brier"] - single["brier_identity"])
    return summary


def _write_synthesis_markdown(report: dict, path: Path) -> None:
    gate1 = report["gate1_reconstruction"]
    gate2 = report["gate2_test_equivalence"]
    gate3 = report["gate3_development_synthesis"]
    gate4 = report["gate4_cold_layer"]
    single = gate4["single_kc_no_history"]
    lines = [
        "# WO-03b 滑动窗口评价器验收", "",
        "主口径 `capped`：首 200 次交互无历史，其后各目标从先验重放前 199 次中的同 KC 历史；"
        "`full` 使用全部前序历史。两者的首 200 次预测相同，差异只发生在有历史位置。", "",
        "| 门 | 实测 | 结果 |", "| --- | --- | --- |",
        f"| 1 测试滑窗重建 | {gate1['windows_checked']:,} 窗、{gate1['students_checked']:,} 学生，"
        f"失配 {gate1['mismatches']} | {'通过' if gate1['passed'] else '失败'} |",
        f"| 2 C11 等价 | {gate2['targets_compared']:,} 目标，最大概率差 "
        f"{gate2['max_probability_difference']:.3g} | {'通过' if gate2['passed'] else '失败'} |",
        f"| 3 开发集合成 | {gate3['targets']:,} 目标；无历史 {gate3['structural_cold']:,}；"
        f"有历史 {gate3['with_history_window']:,} | {'通过' if gate3['passed'] else '失败'} |",
        f"| 4 单 KC 零历史 | {single['n']:,} 目标；常数误差 "
        f"{single['max_cold_probability_difference']:.3g}；Brier 等式差 "
        f"{single['identity_difference']:.3g} | {'通过' if gate4['passed'] else '失败'} |",
        "", f"单 KC 零历史：`c={single['prediction_constant']:.6f}`，"
        f"`q={single['observed_correct_rate']:.6f}`，"
        f"`Brier={single['brier']:.6f}=q(1−q)+(c−q)²`。", "",
        f"整层最小 KC 历史为 0：{gate4['min_history_zero']['n']:,} 目标，"
        f"题目级 Brier {gate4['min_history_zero']['brier']:.6f}。"
        "该层含部分 KC 有历史的多 KC 题，题目级预测不必为常数。", "",
        f"测试侧全量核对耗时 {report['test_elapsed_seconds']:.1f} 秒。"
    ]
    for mode, seconds in report["development_elapsed_seconds"].items():
        lines.append(f"开发集 `{mode}` 全量评价耗时 {seconds:.1f} 秒。")
    if "full_vs_capped_structural_cold_brier_difference" in report:
        lines.append("两口径结构性冷启动层 Brier 差："
                     f"{report['full_vs_capped_structural_cold_brier_difference']:.3g}；"
                     "该差异不解释为方法改进。")
    lines += ["", "测试文件仅用于结构重建和既有 C11 预测的工程等价核对；"
              "未据此选择参数、阈值或方法。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_synthesis(*, history_mode: str = "capped",
                  write_predictions: bool = False) -> dict:
    """Run the full frozen test equivalence gate, then development gates."""
    from experiments.evidence_study import C11, TEST_WINDOW
    from src.paths import TRAIN_FILE

    started = time.perf_counter()
    output = PROJECT_ROOT / "experiments/results/reset_protocol_mask_synthesis.json"
    reference = PROJECT_ROOT / "experiments/results/evidence_v1/test/test_predictions.jsonl"
    audit = {"windows_checked": 0, "students_checked": 0, "mismatches": 0}
    gate2 = {"targets_compared": 0, "max_probability_difference": 0.0,
             "first_difference": None}
    prediction_path = output.with_name("reset_protocol_synth_predictions.jsonl")
    destination = None
    try:
        with reference.open("r", encoding="utf-8") as source:
            interactions = stream_interactions(TEST_WINDOW, test_windows=True, audit=audit)
            for actual in score_sequence(interactions, C11, history_mode="capped"):
                line = source.readline()
                expected = json.loads(line) if line else None
                if expected is None or actual["event_id"] != expected["event_id"]:
                    gate2["first_difference"] = {"event_id": actual["event_id"],
                        "reference_event_id": None if expected is None else expected["event_id"],
                        "reason": "target alignment"}
                    break
                pairs = [("question", actual["prediction"], expected["predictions"]["bkt"])]
                if len(actual["kc_predictions"]) != len(expected["kc_predictions"]["bkt"]):
                    gate2["first_difference"] = {"event_id": actual["event_id"], "reason": "KC length"}
                    break
                pairs.extend((f"kc[{i}]", a, b) for i, (a, b) in enumerate(
                    zip(actual["kc_predictions"], expected["kc_predictions"]["bkt"])))
                for name, a, b in pairs:
                    difference = abs(a - b)
                    gate2["max_probability_difference"] = max(gate2["max_probability_difference"], difference)
                    if difference > 1e-12:
                        gate2["first_difference"] = {"event_id": actual["event_id"],
                            "field": name, "actual": a, "expected": b,
                            "absolute_difference": difference}
                        break
                if gate2["first_difference"] is not None:
                    break
                gate2["targets_compared"] += 1
            extra_reference = source.readline() if gate2["first_difference"] is None else None
            if extra_reference:
                gate2["first_difference"] = {"event_id": json.loads(extra_reference)["event_id"],
                                              "reason": "reference has extra targets"}
        gate1 = {**audit, "passed": audit["windows_checked"] == 383823 and
                 audit["students_checked"] == 3613 and audit["mismatches"] == 0}
        gate2["passed"] = gate2["first_difference"] is None and gate2["targets_compared"] == 1102810
        report = {"protocol": "sliding_200_first_window_all_targets", "history_cap": 199,
                  "parameters": "C11", "gate1_reconstruction": gate1,
                  "gate2_test_equivalence": gate2,
                  "test_elapsed_seconds": time.perf_counter() - started}
        if not gate1["passed"] or not gate2["passed"]:
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return report

        cold_probability = C11.initial_mastery * (1 - C11.slip) + (1 - C11.initial_mastery) * C11.guess
        from experiments.evidence_study import C11 as params
        modes = ("capped", "full") if history_mode == "full" else ("capped",)
        dev_reports = {}
        dev_seconds = {}
        if write_predictions:
            destination = prediction_path.open("w", encoding="utf-8")
        for mode in modes:
            mode_started = time.perf_counter()
            summary = _fresh_summary()
            interactions = stream_interactions(TRAIN_FILE, test_windows=False)
            for row in score_sequence(interactions, params, history_mode=mode):
                _accumulate(summary, row, cold_probability)
                if destination and mode == history_mode:
                    destination.write(json.dumps(row, ensure_ascii=False) + "\n")
            dev_reports[mode] = _finalize_summary(summary, cold_probability)
            dev_seconds[mode] = time.perf_counter() - mode_started
        capped = dev_reports["capped"]
        report["gate3_development_synthesis"] = {
            "targets": capped["targets"], "structural_cold": capped["structural_cold"],
            "with_history_window": capped["with_history_window"],
            "passed": (capped["targets"], capped["structural_cold"],
                       capped["with_history_window"]) == (3557113, 2312600, 1244513),
        }
        single = capped["single_kc_no_history"]
        report["gate4_cold_layer"] = {
            "single_kc_no_history": single,
            "min_history_zero": capped["min_history_zero"],
            "note": "Min-history-zero includes multi-KC questions with mixed KC histories; question predictions need not be constant.",
            "passed": single["max_cold_probability_difference"] <= 1e-12 and
                      single["identity_difference"] <= 1e-12,
        }
        report["development_modes"] = dev_reports
        report["development_elapsed_seconds"] = dev_seconds
        if "full" in dev_reports:
            report["full_vs_capped_structural_cold_brier_difference"] = abs(
                dev_reports["full"]["structural_cold_brier"] -
                dev_reports["capped"]["structural_cold_brier"])
        report["full_vs_capped_cold_note"] = (
            "Both modes score the first 200 interactions without history; differences occur only after that prefix.")
        report["elapsed_seconds"] = time.perf_counter() - started
        report["prediction_file"] = str(prediction_path) if destination else None
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_synthesis_markdown(report, output.with_suffix(".md"))
        return report
    finally:
        if destination:
            destination.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--history-mode", choices=("capped", "full"), default="capped")
    parser.add_argument("--write-predictions", action="store_true")
    args = parser.parse_args()
    if args.regression:
        report = run_regression(args.max_rows)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    else:
        report = run_synthesis(history_mode=args.history_mode,
                               write_predictions=args.write_predictions)
        print(json.dumps({key: value for key, value in report.items() if key.startswith("gate")},
                         ensure_ascii=False, indent=2))
        if any(not value["passed"] for key, value in report.items() if key.startswith("gate")):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
