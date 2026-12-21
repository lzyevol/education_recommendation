"""Full-history replay with frozen capped refit parameters, for reference only."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import fsum
from pathlib import Path

from experiments.c11_baseline import CATEGORIES, bootstrap_intervals
from experiments.constant_baseline import OUTPUT as CONSTANT_OUTPUT
from experiments.constant_strata import LAYERS, LEVELS
from experiments.select_params_reset import G, T, _full_constant_stats, _outer_replay
from src.paths import PROJECT_ROOT


OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_unreestimated_full"
FROZEN_REFIT = PROJECT_ROOT / "experiments/results/bkt_refit/report.json"
EXPECTED_STUDENTS = 11_563
EXPECTED_TARGETS = 3_557_113
EXPECTED_PREFIX = 2_312_600


def _membership(refit: dict, constant: dict) -> tuple[dict[int, int], list[dict]]:
    split_path = Path(refit["split_file"])
    split_bytes = split_path.read_bytes()
    digest = hashlib.sha256(split_bytes).hexdigest()
    if digest != refit["split_sha256"] or digest != constant["split_sha256"]:
        raise ValueError("frozen student split hash differs")
    membership = {}
    splits = json.loads(split_bytes)
    for outer in splits["outer_folds"]:
        fold = outer["fold"]
        train = set(outer["train_student_ids"])
        evaluation = set(outer["eval_student_ids"])
        if train & evaluation:
            raise ValueError(f"outer fold {fold} has student overlap")
        for uid in evaluation:
            if uid in membership:
                raise ValueError(f"student {uid} appears in two outer folds")
            membership[uid] = fold
    parameters = sorted(refit["outer_parameters"], key=lambda row: row["outer_fold"])
    if (len(membership) != EXPECTED_STUDENTS or len(parameters) != 5 or
            [row["outer_fold"] for row in parameters] != list(range(5))):
        raise ValueError("frozen parameters or split coverage incomplete")
    for outer, selected in zip(splits["outer_folds"], parameters):
        if (selected["outer_fold"] != outer["fold"] or
                selected["eval_student_count"] != len(outer["eval_student_ids"])):
            raise ValueError("outer parameters do not match frozen split")
    return membership, parameters


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    refit = json.loads(FROZEN_REFIT.read_text(encoding="utf-8"))
    constant = json.loads((CONSTANT_OUTPUT / "report.json").read_text(encoding="utf-8"))
    if refit["fixed_anchors"] != {"guess": G, "transition": T}:
        raise ValueError("frozen G/T differ from unreestimated replay anchors")
    membership, parameters = _membership(refit, constant)
    output.mkdir(parents=True)
    student_path = output / "student_sufficient_stats.jsonl"
    metrics, coverage = _outer_replay(parameters, membership, student_path,
                                      history_mode="full")
    if coverage != {"students": EXPECTED_STUDENTS,
                    "question_targets": EXPECTED_TARGETS,
                    "unique_student_ids": EXPECTED_STUDENTS}:
        raise ValueError("unreestimated full replay coverage differs")
    constant_path = output / "constant_student_sufficient_stats.jsonl"
    constant_metrics = _full_constant_stats(student_path, constant, constant_path)
    for level in LEVELS:
        for category in CATEGORIES:
            if metrics[level][category]["count"] != constant_metrics[level][category]["count"]:
                raise ValueError(f"full constant target mismatch: {level}/{category}")
        if sum(metrics[level][layer]["count"] for layer in LAYERS) != metrics[level]["overall"]["count"]:
            raise ValueError(f"full history layers do not partition {level}")
    if metrics["question"]["overall"]["count"] - metrics["question"]["with_history"]["count"] != EXPECTED_PREFIX:
        raise ValueError("structural cold prefix count differs")
    intervals = bootstrap_intervals(student_path, constant_path, categories=CATEGORIES)
    for interval in intervals.values():
        interval["unreestimated_brier_95"] = interval.pop("c11_brier_95")
    comparisons = {}
    for category in CATEGORIES:
        cells = ("2", "3-5", "6+") if category == "main" else (category,)
        base_n = sum(constant_metrics["question"][cell]["count"] for cell in cells)
        base_loss = fsum(constant_metrics["question"][cell]["squared_error_sum"]
                         for cell in cells)
        base_brier = base_loss / base_n
        model = metrics["question"][category]["brier"]
        comparisons[category] = {"count": metrics["question"][category]["count"],
                                 "constant_brier": base_brier,
                                 "unreestimated_brier": model,
                                 "delta_constant_minus_unreestimated": base_brier - model}
    report = {
        "task": "Phase A step 2 unreestimated full replay",
        "protocol": "PROTOCOL §9 v4 full student cumulative",
        "role": "上界参考，不用于判定",
        "frozen_parameter_source": str(FROZEN_REFIT),
        "split_sha256": refit["split_sha256"],
        "fixed_anchors": refit["fixed_anchors"],
        "outer_parameters": parameters,
        "metrics": metrics,
        "constant_metrics": constant_metrics,
        "question_comparisons": comparisons,
        "bootstrap": {"unit": "student", "replicates": 10_000,
                      "seed": 20261128, "vs_constant": intervals},
        "student_statistics_file": str(student_path),
        "constant_student_statistics_file": str(constant_path),
        "coverage": coverage,
        "main_share": metrics["question"]["main"]["count"] / EXPECTED_TARGETS,
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Phase A 步骤 2：full 未重估版", "",
             "沿用 capped 受约束 refit 每折 L0/S，G=0.20、T=0.05。",
             "上界参考，不用于判定；不将不同协议的结果作方法收益解释。", "",
             "| full 题目层 | 目标数 | 未重估 Brier | 训练常数 Brier | 常数−未重估 ΔB |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for category in CATEGORIES:
        row = comparisons[category]
        lines.append(f"| {category} | {row['count']:,} | "
                     f"{row['unreestimated_brier']:.12f} | "
                     f"{row['constant_brier']:.12f} | "
                     f"{row['delta_constant_minus_unreestimated']:.12f} |")
    lines.extend(["", f"full 主层占比：{report['main_share']:.6%}。",
                  "常数参照只用对应外层训练学生估计，并按 full 历史层重新归类。",
                  "区间与题目衍生 KC 指标见 report.json。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"coverage": coverage, "main_share": report["main_share"],
                      "question_comparisons": comparisons}, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
