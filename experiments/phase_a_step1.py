"""Phase A gate 1: exact C11 agreement on the structural cold prefix.

Run with ``python -m experiments.phase_a_step1`` after the full history
selector is ready. This audits all development students without fitting.
"""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

from experiments.reset_protocol import Interaction, score_sequence, stream_interactions
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_step1"
C11 = BKTParameters(0.30, 0.05, 0.20, 0.05)
EXPECTED_STUDENTS = 11_563
EXPECTED_TARGETS = 3_557_113
EXPECTED_COLD_TARGETS = 2_312_600


class ColdPredictionMismatch(RuntimeError):
    def __init__(self, detail: dict):
        self.detail = detail
        super().__init__(
            f"gate 1 first mismatch: event_id={detail['event_id']}; "
            f"field={detail['field']}; absolute_difference={detail.get('absolute_difference')}"
        )


def _probability_difference(full: dict, capped: dict) -> dict | None:
    event_id = full["event_id"]
    for field in ("event_id", "student_id", "question_id", "knowledge_point_ids",
                  "correct", "sequence_position"):
        if full[field] != capped[field]:
            return {"event_id": event_id, "field": field,
                    "full": full[field], "capped": capped[field],
                    "absolute_difference": None}
    if len(full["kc_predictions"]) != len(capped["kc_predictions"]):
        return {"event_id": event_id, "field": "kc_prediction_count",
                "full": len(full["kc_predictions"]),
                "capped": len(capped["kc_predictions"]),
                "absolute_difference": None}
    probabilities = [("question", full["prediction"], capped["prediction"])]
    probabilities.extend((f"kc[{index}]", a, b) for index, (a, b) in enumerate(
        zip(full["kc_predictions"], capped["kc_predictions"], strict=True)))
    for field, a, b in probabilities:
        difference = abs(a - b)
        if difference != 0.0:
            return {"event_id": event_id, "field": field,
                    "full": a, "capped": b,
                    "absolute_difference": difference}
    return None


def compare_student(events: list[Interaction],
                    params: BKTParameters = C11) -> tuple[int, int, float]:
    """Run full C11 once; compare every position <200 with capped C11."""
    prefix = events[:200]
    capped_rows = iter(score_sequence(prefix, params, history_mode="capped"))
    target_count = 0
    cold_count = 0
    max_difference = 0.0
    for position, full in enumerate(score_sequence(events, params, history_mode="full")):
        if full["event_id"] != events[position].event_id or full["sequence_position"] != position:
            raise ColdPredictionMismatch({"event_id": events[position].event_id,
                "field": "full_target_alignment", "full": full["event_id"],
                "capped": events[position].event_id, "absolute_difference": None})
        target_count += 1
        if position >= 200:
            continue
        capped = next(capped_rows)
        if not full["structural_cold"] or not capped["structural_cold"]:
            raise ColdPredictionMismatch({"event_id": full["event_id"],
                "field": "structural_cold", "full": full["structural_cold"],
                "capped": capped["structural_cold"], "absolute_difference": None})
        difference = _probability_difference(full, capped)
        if difference is not None:
            raise ColdPredictionMismatch(difference)
        cold_count += 1
    if target_count != len(events) or cold_count != len(prefix):
        raise ValueError("scorer emitted an unexpected target count")
    if next(capped_rows, None) is not None:
        raise ValueError("capped scorer emitted an extra prefix target")
    return target_count, cold_count, max_difference


def _write_report(output: Path, report: dict) -> None:
    if output.exists():
        raise FileExistsError(f"result directory already exists: {output}")
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gate = report["gate_1"]
    lines = [
        "# Phase A 步骤 1：门 1",
        "",
        "`full` C11 对开发集每名学生的完整序列评分一次；对序列位置 `<200` 的目标，"
        "逐 `event_id` 与 `capped` C11 的题目及 KC 概率作严格相等比较。",
        "",
        f"- 通过：{gate['passed']}",
        f"- 学生：{gate['student_count']:,}",
        f"- full 目标：{gate['full_target_count']:,}",
        f"- 前 200 次比对目标：{gate['cold_target_count_compared']:,}",
        f"- 最大绝对概率差：{gate['max_absolute_probability_difference']}",
    ]
    if gate["first_difference"] is not None:
        lines.append(f"- 首个不一致：`{json.dumps(gate['first_difference'], ensure_ascii=False)}`")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_gate(output: Path = OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError(f"result directory already exists: {output}")
    student_count = 0
    target_count = 0
    cold_count = 0
    max_difference = 0.0
    first_difference = None
    seen = set()
    for uid, group in groupby(stream_interactions(TRAIN_FILE, test_windows=False),
                              key=lambda event: event.student_id):
        if uid in seen:
            raise ValueError(f"student {uid} is not contiguous")
        seen.add(uid)
        events = list(group)
        student_count += 1
        try:
            n, cold_n, difference = compare_student(events)
        except ColdPredictionMismatch as error:
            first_difference = error.detail
            if first_difference["absolute_difference"] is not None:
                max_difference = max(max_difference, first_difference["absolute_difference"])
            break
        target_count += n
        cold_count += cold_n
        max_difference = max(max_difference, difference)
        if student_count % 2000 == 0:
            print(f"Phase A gate 1: {student_count:,} students", flush=True)
    passed = (first_difference is None and student_count == EXPECTED_STUDENTS
              and target_count == EXPECTED_TARGETS and cold_count == EXPECTED_COLD_TARGETS
              and max_difference == 0.0)
    report = {
        "task": "Phase A step 1",
        "protocol": "PROTOCOL §9 v4 full; capped reference",
        "source_file": str(TRAIN_FILE),
        "parameter_set": {"L0": 0.30, "T": 0.05, "G": 0.20, "S": 0.05},
        "gate_1": {
            "passed": passed,
            "student_count": student_count,
            "full_target_count": target_count,
            "cold_target_count_compared": cold_count,
            "max_absolute_probability_difference": max_difference,
            "first_difference": first_difference,
            "expected_counts": {"students": EXPECTED_STUDENTS,
                                "full_targets": EXPECTED_TARGETS,
                                "cold_targets": EXPECTED_COLD_TARGETS},
        },
    }
    _write_report(output, report)
    print(json.dumps(report["gate_1"], ensure_ascii=False, indent=2), flush=True)
    if first_difference is not None:
        raise ColdPredictionMismatch(first_difference)
    if not passed:
        raise RuntimeError("gate 1 count or exact-probability check failed; stop")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run_gate(args.output)


if __name__ == "__main__":
    main()
