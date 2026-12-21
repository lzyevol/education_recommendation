"""Check that full C11 is actually wired on fixed post-prefix targets."""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

from experiments.phase_a_step1 import C11
from experiments.reset_protocol import score_sequence, stream_interactions
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_wiring"
EXPECTED_STUDENTS = 11_563
EXPECTED_POST_PREFIX = 1_244_513
SAMPLE_LIMIT = 20


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    students = targets = different = different_over_1e_12 = 0
    max_difference = 0.0
    examples = []
    seen = set()
    for uid, group in groupby(stream_interactions(TRAIN_FILE, test_windows=False),
                              key=lambda event: event.student_id):
        if uid in seen:
            raise ValueError(f"non-contiguous student {uid}")
        seen.add(uid)
        students += 1
        events = list(group)
        full_rows = score_sequence(events, C11, history_mode="full")
        capped_rows = score_sequence(events, C11, history_mode="capped")
        for full, capped in zip(full_rows, capped_rows, strict=True):
            if (full["event_id"] != capped["event_id"] or
                    full["sequence_position"] != capped["sequence_position"]):
                raise ValueError(f"target alignment differs at {full['event_id']} / {capped['event_id']}")
            if full["sequence_position"] < 200:
                continue
            targets += 1
            difference = abs(full["prediction"] - capped["prediction"])
            max_difference = max(max_difference, difference)
            if difference != 0.0:
                different += 1
                if difference > 1e-12:
                    different_over_1e_12 += 1
                if len(examples) < SAMPLE_LIMIT:
                    examples.append({"event_id": full["event_id"],
                                     "student_id": uid,
                                     "sequence_position": full["sequence_position"],
                                     "full_prediction": full["prediction"],
                                     "capped_prediction": capped["prediction"]})
        if students % 2000 == 0:
            print(f"Phase A wiring: {students:,} students", flush=True)
    passed = (students == EXPECTED_STUDENTS and targets == EXPECTED_POST_PREFIX
              and different > 0 and len(examples) == SAMPLE_LIMIT)
    report = {
        "task": "Phase A full C11 wiring check",
        "protocol": "PROTOCOL §9 v4 full versus capped on fixed position >=200 targets",
        "source_file": str(TRAIN_FILE),
        "parameters": {"L0": 0.30, "T": 0.05, "G": 0.20, "S": 0.05},
        "student_count": students,
        "post_prefix_target_count": targets,
        "different_target_count": different,
        "different_above_1e_12_count": different_over_1e_12,
        "different_target_fraction": different / targets if targets else None,
        "max_absolute_probability_difference": max_difference,
        "examples": examples,
        "gate": {"passed": passed, "require_different_target_count_positive": True,
                 "expected_students": EXPECTED_STUDENTS,
                 "expected_post_prefix_targets": EXPECTED_POST_PREFIX},
    }
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Phase A full C11 接线检查", "",
             "固定序列位置 ≥200 的同一目标集合，按 `event_id` 对齐 full 与 capped C11。",
             "两套协议的差异只用于接线诊断，不作方法改善解释。", "",
             f"学生 {students:,}；目标 {targets:,}；预测不同 {different:,} "
             f"（{different / targets:.2%}）；超过 1e-12 的不同 {different_over_1e_12:,}；"
             f"最大绝对概率差 {max_difference:.12f}。", "",
             "| event_id | full 预测 | capped 预测 |",
             "| --- | ---: | ---: |"]
    lines.extend(f"| {row['event_id']} | {row['full_prediction']:.12f} | "
                 f"{row['capped_prediction']:.12f} |" for row in examples)
    lines.extend(["", f"接线门通过：{passed}。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "student_count", "post_prefix_target_count", "different_target_count",
        "different_above_1e_12_count", "max_absolute_probability_difference", "gate")},
        ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError("full C11 wiring check failed; stop before refit")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
