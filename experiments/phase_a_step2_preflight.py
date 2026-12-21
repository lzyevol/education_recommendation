"""Check the unreestimated full refit's fixed cold prefix before fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import fsum
from pathlib import Path

from src.paths import PROJECT_ROOT


REFIT = PROJECT_ROOT / "experiments/results/bkt_refit/report.json"
OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_step2_preflight"
EXPECTED_STUDENTS = 11_563
EXPECTED_PREFIX_TARGETS = 2_312_600
EXPECTED_PREFIX_POSITIVES = 1_808_471
TOLERANCE = 1e-12


def _prefix_brier(n: int, positive: int, prediction: float) -> float:
    if not 0 <= positive <= n:
        raise ValueError("invalid prefix label counts")
    return positive * (1 - prediction) ** 2 + (n - positive) * prediction ** 2


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    refit = json.loads(REFIT.read_text(encoding="utf-8"))
    split_path = Path(refit["split_file"])
    split_bytes = split_path.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    if split_sha != refit["split_sha256"]:
        raise ValueError("frozen split hash differs from capped refit")
    splits = json.loads(split_bytes)
    membership = {}
    for outer in splits["outer_folds"]:
        fold = outer["fold"]
        training = set(outer["train_student_ids"])
        evaluation = set(outer["eval_student_ids"])
        if training & evaluation:
            raise ValueError(f"outer fold {fold} overlaps")
        for uid in evaluation:
            if uid in membership:
                raise ValueError(f"student {uid} assigned to multiple folds")
            membership[uid] = fold
    params = {row["outer_fold"]: row for row in refit["outer_parameters"]}
    if set(params) != set(range(5)) or len(membership) != EXPECTED_STUDENTS:
        raise ValueError("frozen split or parameter coverage differs")
    guess = refit["fixed_anchors"]["guess"]
    rates = {fold: guess + (1 - guess - row["selected_slip"]) * row["selected_l0"]
             for fold, row in params.items()}
    max_anchor_error = max(abs(rates[fold] - row["outer_train_correct_rate"])
                           for fold, row in params.items())
    seen = set()
    n = positive = 0
    losses = []
    per_fold = {fold: {"students": 0, "targets": 0, "positive": 0, "loss": 0.0,
                       "cold_prediction": rate} for fold, rate in rates.items()}
    student_path = Path(refit["student_statistics_file"])
    with student_path.open("r", encoding="utf-8") as source:
        for line in source:
            student = json.loads(line)
            uid = student["student_id"]
            fold = student["outer_fold"]
            if uid in seen or membership.get(uid) != fold:
                raise ValueError(f"student {uid} repeated or in wrong outer fold")
            seen.add(uid)
            cells = student["levels"]["question"]
            prefix_n = cells["overall"]["count"] - cells["with_history"]["count"]
            prefix_y = cells["overall"]["positive"] - cells["with_history"]["positive"]
            if prefix_n != min(200, cells["overall"]["count"]):
                raise ValueError(f"student {uid} has wrong structural prefix count")
            loss = _prefix_brier(prefix_n, prefix_y, rates[fold])
            n += prefix_n
            positive += prefix_y
            losses.append(loss)
            per_fold[fold]["students"] += 1
            per_fold[fold]["targets"] += prefix_n
            per_fold[fold]["positive"] += prefix_y
            per_fold[fold]["loss"] += loss
    if seen != set(membership):
        raise ValueError("frozen student statistics do not cover split")
    observed = fsum(losses) / n
    capped_history_zero = refit["metrics"]["question"]["0"]["brier"]
    difference = observed - capped_history_zero
    passed = (len(seen) == EXPECTED_STUDENTS and n == EXPECTED_PREFIX_TARGETS
              and positive == EXPECTED_PREFIX_POSITIVES
              and max_anchor_error <= TOLERANCE and abs(difference) <= TOLERANCE)
    report = {
        "task": "Phase A step 2 unreestimated prefix preflight",
        "protocol": "fixed first-200 target set; per-fold frozen capped L0/S evaluated as full prefix",
        "source_refit": str(REFIT), "split_file": str(split_path),
        "split_sha256": split_sha, "student_statistics_file": str(student_path),
        "student_count": len(seen), "prefix_target_count": n,
        "prefix_positive_count": positive,
        "unreestimated_full_prefix_brier": observed,
        "capped_refit_history_zero_brier": capped_history_zero,
        "max_prefix_prediction_minus_outer_train_rate": max_anchor_error,
        "per_fold": per_fold,
        "gate": {"passed": passed, "tolerance": TOLERANCE,
                 "expected_students": EXPECTED_STUDENTS,
                 "expected_prefix_targets": EXPECTED_PREFIX_TARGETS,
                 "expected_prefix_positives": EXPECTED_PREFIX_POSITIVES},
    }
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Phase A 步骤 2：未重估版前缀预检", "",
             "固定每名学生前 200 次目标，使用冻结 capped refit 的各外层 L0/S 解析预测。",
             "与 capped 历史 0 层分属不同目标集合；该对照仅用于新增门槛核对。", "",
             f"学生 {len(seen):,}；固定前缀目标 {n:,}；正确 {positive:,}。",
             f"未重估 full 前缀 Brier：{observed:.15f}。",
             f"capped refit 历史 0 层 Brier：{capped_history_zero:.15f}（六位小数 0.168454）。",
             f"按解析 L0 锚点，前缀 p0 与各折训练正确率的最大差：{max_anchor_error:.3g}。",
             f"同值容差 {TOLERANCE}。",
             f"新增前缀门通过：{passed}。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "student_count", "prefix_target_count", "prefix_positive_count",
        "unreestimated_full_prefix_brier", "capped_refit_history_zero_brier",
        "max_prefix_prediction_minus_outer_train_rate", "gate")},
        ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError("step 2 unreestimated prefix Brier gate failed; stop before full refit")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
