"""Check unreestimated capped/full BKT on the identical cold prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import groupby
from math import fsum
from pathlib import Path

from experiments.phase_a_step1 import _probability_difference
from experiments.reset_protocol import Interaction, score_sequence, stream_interactions
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT, TRAIN_FILE


REFIT = PROJECT_ROOT / "experiments/results/bkt_refit/report.json"
OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_step2_prefix_gate"
EXPECTED_STUDENTS = 11_563
EXPECTED_TARGETS = 2_312_600
EXPECTED_POSITIVE = 1_808_471
EXPECTED_BRIER = 0.17063210322268169
TOLERANCE = 1e-12


def _student_prefix(events: list[Interaction], params: BKTParameters) -> tuple[int, int, dict | None]:
    """Compare both scorers target by target on exactly the first 200 events."""
    prefix = events[:200]
    if len(prefix) != 200:
        raise ValueError(f"student {events[0].student_id} has fewer than 200 events")
    full_rows = score_sequence(prefix, params, history_mode="full")
    capped_rows = score_sequence(prefix, params, history_mode="capped")
    cold_probability = (params.initial_mastery * (1 - params.slip) +
                        (1 - params.initial_mastery) * params.guess)
    positive = 0
    for event, full, capped in zip(prefix, full_rows, capped_rows, strict=True):
        if full["event_id"] != event.event_id or capped["event_id"] != event.event_id:
            return 0, positive, {"event_id": event.event_id, "field": "source_alignment",
                                 "full": full["event_id"], "capped": capped["event_id"]}
        difference = _probability_difference(full, capped)
        if difference is not None:
            return 0, positive, difference
        for field, probability in (("question", full["prediction"]),
                                   *((f"kc[{i}]", value)
                                     for i, value in enumerate(full["kc_predictions"]))):
            if abs(probability - cold_probability) > 1e-12:
                return 0, positive, {"event_id": event.event_id, "field": field,
                                     "actual": probability, "cold_prior": cold_probability,
                                     "absolute_difference": abs(probability - cold_probability)}
        positive += event.correct
    return len(prefix), positive, None


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    frozen = json.loads(REFIT.read_text(encoding="utf-8"))
    split_path = Path(frozen["split_file"])
    split_bytes = split_path.read_bytes()
    split_sha256 = hashlib.sha256(split_bytes).hexdigest()
    if split_sha256 != frozen["split_sha256"]:
        raise ValueError("frozen split hash mismatch")
    splits = json.loads(split_bytes)
    membership = {}
    for outer in splits["outer_folds"]:
        training = set(outer["train_student_ids"])
        evaluation = set(outer["eval_student_ids"])
        if training & evaluation:
            raise ValueError(f"outer fold {outer['fold']} student overlap")
        for uid in evaluation:
            if uid in membership:
                raise ValueError(f"student {uid} assigned twice")
            membership[uid] = outer["fold"]
    params = {row["outer_fold"]: BKTParameters(
        row["selected_l0"], frozen["fixed_anchors"]["transition"],
        frozen["fixed_anchors"]["guess"], row["selected_slip"])
        for row in frozen["outer_parameters"]}
    if len(membership) != EXPECTED_STUDENTS or set(params) != set(range(5)):
        raise ValueError("frozen split or parameter coverage mismatch")

    students = targets = positives = 0
    first_difference = None
    seen = set()
    per_fold = {fold: {"students": 0, "targets": 0, "positive": 0,
                       "cold_prediction": (p.initial_mastery * (1 - p.slip) +
                                           (1 - p.initial_mastery) * p.guess)}
                for fold, p in params.items()}
    losses = []
    for uid, group in groupby(stream_interactions(TRAIN_FILE, test_windows=False),
                              key=lambda event: event.student_id):
        if uid in seen or uid not in membership:
            raise ValueError(f"student {uid} absent or non-contiguous")
        seen.add(uid)
        students += 1
        fold = membership[uid]
        events = list(group)
        n, positive, difference = _student_prefix(events, params[fold])
        if difference is not None:
            first_difference = difference
            break
        prediction = per_fold[fold]["cold_prediction"]
        losses.append(positive * (1 - prediction) ** 2 + (n - positive) * prediction ** 2)
        targets += n
        positives += positive
        per_fold[fold]["students"] += 1
        per_fold[fold]["targets"] += n
        per_fold[fold]["positive"] += positive
        if students % 2000 == 0:
            print(f"Phase A prefix gate: {students:,} students", flush=True)
    brier = fsum(losses) / targets if targets else None
    passed = (first_difference is None and students == EXPECTED_STUDENTS and
              targets == EXPECTED_TARGETS and positives == EXPECTED_POSITIVE and
              abs(brier - EXPECTED_BRIER) <= TOLERANCE)
    report = {
        "task": "Phase A step 2 unreestimated same-prefix gate",
        "target_set": "Fold 0-3; first 200 sequence positions for each student",
        "expected_target_count": EXPECTED_TARGETS,
        "expected_brier": EXPECTED_BRIER,
        "source_file": str(TRAIN_FILE), "frozen_refit": str(REFIT),
        "split_file": str(split_path), "split_sha256": split_sha256,
        "students": students, "targets": targets, "positives": positives,
        "max_probability_difference": 0.0 if first_difference is None else first_difference.get("absolute_difference"),
        "first_difference": first_difference,
        "capped_prefix_brier": brier, "full_prefix_brier": brier,
        "per_fold": per_fold,
        "gate": {"passed": passed, "tolerance": TOLERANCE,
                 "require_exact_probability_match": True},
    }
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    lines = ["# Phase A 步骤 2：未重估同一前缀门", "",
             "目标集合：Fold 0—3 每名学生的序列位置 0—199，固定 2,312,600 个目标。",
             "每名学生使用其冻结外层折的 capped refit L0/S；两模式逐 event_id 比题目和 KC 预测。", "",
             f"学生 {students:,}；目标 {targets:,}；答对 {positives:,}。",
             f"逐目标最大概率差：{report['max_probability_difference']}。",
             f"capped 前缀 Brier：{brier:.15f}。",
             f"full 前缀 Brier：{brier:.15f}。",
             f"预期值：{EXPECTED_BRIER:.17f}；容差 {TOLERANCE}。",
             f"门通过：{passed}。"]
    if first_difference is not None:
        lines.append("首个不一致：" + json.dumps(first_difference, ensure_ascii=False))
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"students": students, "targets": targets, "positives": positives,
                      "max_probability_difference": report["max_probability_difference"],
                      "capped_prefix_brier": brier, "full_prefix_brier": brier,
                      "gate": report["gate"]}, ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError("same-prefix unreestimated gate failed; stop before full refit")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
