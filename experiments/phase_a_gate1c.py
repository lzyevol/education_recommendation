"""Audit full C11 Brier by frozen history strata before the full refit."""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from math import fsum
from pathlib import Path

from experiments.constant_strata import LAYERS, history_bucket
from experiments.phase_a_step1 import C11
from experiments.reset_protocol import score_sequence, stream_interactions
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_gate1c"
CAPPED_C11 = PROJECT_ROOT / "experiments/results/baselines/c11/report.json"
SYNTHESIS = PROJECT_ROOT / "experiments/results/reset_protocol_mask_synthesis.json"
GATE1 = PROJECT_ROOT / "experiments/results/phase_a_step1/report.json"
CATEGORIES = ("overall", "main", "with_history", "structural_cold", *LAYERS)
EXPECTED_STUDENTS = 11_563
EXPECTED_TARGETS = 3_557_113
TOLERANCE = 1e-12


def _summarize(counts: dict, positives: dict, loss_parts: dict) -> dict:
    return {category: {"count": counts[category],
                       "positive": positives[category],
                       "squared_error_sum": fsum(loss_parts[category]),
                       "brier": fsum(loss_parts[category]) / counts[category]
                       if counts[category] else None}
            for category in CATEGORIES}


def _structural_cold_check(metric: dict, gate1: dict) -> tuple[float, float, bool]:
    """Use label counts, not an eventwise Brier accumulator, as reference."""
    n = metric["count"]
    positive = metric["positive"]
    p = 0.425
    analytic = (positive * (1 - p) ** 2 + (n - positive) * p ** 2) / n
    difference = metric["brier"] - analytic
    passed = (abs(difference) <= TOLERANCE and gate1["passed"] and
              gate1["max_absolute_probability_difference"] == 0.0 and
              gate1["cold_target_count_compared"] == n)
    return analytic, difference, passed


def run(output: Path = OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    capped = json.loads(CAPPED_C11.read_text(encoding="utf-8"))["metrics"]["question"]
    synthesis = json.loads(SYNTHESIS.read_text(encoding="utf-8"))
    old_structural_summary = synthesis["development_modes"]["capped"]["structural_cold_brier"]
    gate1 = json.loads(GATE1.read_text(encoding="utf-8"))["gate_1"]
    counts = {category: 0 for category in CATEGORIES}
    positives = {category: 0 for category in CATEGORIES}
    loss_parts = {category: [] for category in CATEGORIES}
    students = 0
    seen = set()
    for uid, group in groupby(stream_interactions(TRAIN_FILE, test_windows=False),
                              key=lambda event: event.student_id):
        if uid in seen:
            raise ValueError(f"non-contiguous student {uid}")
        seen.add(uid)
        students += 1
        local = {category: 0.0 for category in CATEGORIES}
        for score in score_sequence(group, C11, history_mode="full"):
            category = history_bucket(score["min_history"])
            selected = ["overall", category]
            if score["sequence_position"] < 200:
                selected.append("structural_cold")
            else:
                selected.append("with_history")
            if score["min_history"] >= 2:
                selected.append("main")
            label = score["correct"]
            squared = (score["prediction"] - label) ** 2
            for name in selected:
                counts[name] += 1
                positives[name] += label
                local[name] += squared
        for category in CATEGORIES:
            loss_parts[category].append(local[category])
        if students % 2000 == 0:
            print(f"Phase A gate 1c: {students:,} students", flush=True)
    metrics = _summarize(counts, positives, loss_parts)
    layer_sum = sum(metrics[category]["count"] for category in LAYERS)
    weighted = fsum(metrics[category]["squared_error_sum"] for category in LAYERS) / counts["overall"]
    comparisons = {}
    for category in LAYERS:
        full_brier = metrics[category]["brier"]
        capped_brier = capped[category]["brier"]
        comparisons[category] = {"full_brier": full_brier,
                                 "capped_brier": capped_brier,
                                 "same_within_1e_12": abs(capped_brier - full_brier) <= TOLERANCE,
                                 "full_lower": full_brier < capped_brier}
    capped_structural, structural_difference, structural_pass = _structural_cold_check(
        metrics["structural_cold"], gate1)
    historical_layers_pass = all(
        not comparisons[category]["same_within_1e_12"] and comparisons[category]["full_lower"]
        for category in ("1", "2", "3-5", "6+"))
    cold_layer_pass = comparisons["0"]["same_within_1e_12"]
    counts_pass = (students == EXPECTED_STUDENTS and counts["overall"] == EXPECTED_TARGETS
                   and layer_sum == EXPECTED_TARGETS and counts["structural_cold"] == 2_312_600
                   and abs(weighted - metrics["overall"]["brier"]) <= TOLERANCE)
    passed = cold_layer_pass and historical_layers_pass and structural_pass and counts_pass
    report = {"task": "Phase A gate 1c", "protocol": "PROTOCOL §9 v4 full",
              "source_file": str(TRAIN_FILE), "parameters": {"L0": 0.30, "T": 0.05,
              "G": 0.20, "S": 0.05}, "students": students, "metrics": metrics,
              "comparison_to_capped": comparisons,
              "cold_definition_note": "History-0 and structural first-200 cold are distinct strata; "
                                      "0.295324 is rounded capped history-0 Brier.",
              "capped_structural_cold_brier": capped_structural,
              "old_eventwise_structural_cold_brier": old_structural_summary,
              "structural_cold_reference_rule": "analytic label-count Brier at p=0.425; "
                                                "gate 1 exact-prefix prediction equality",
              "structural_cold_analytic_residual": structural_difference,
              "checks": {"counts_and_partition": counts_pass,
                         "history_0_same_within_1e_12": cold_layer_pass,
                         "structural_cold_same_within_1e_12": structural_pass,
                         "history_1_2_3to5_6plus_lower_and_distinct": historical_layers_pass,
                         "passed": passed, "tolerance": TOLERANCE}}
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    lines = ["# Phase A 门 1c：full C11 分层核对", "",
             "历史 0 层按目标前可用同 KC 历史最小值分层；结构性冷启动单列为序列前 200 次。",
             "用户给出的 0.295324 是 capped 历史 0 层的六位小数，核对使用旧报告未舍入值。",
             "结构性冷启动按标签数与固定 p=0.425 解析计算；门 1 已逐目标证明两模式概率严格相等。", "",
             "| 层（协议不同，不可相加或相减） | full 目标 | full Brier | capped Brier |",
             "| --- | ---: | ---: | ---: |"]
    for category in LAYERS:
        row = comparisons[category]
        lines.append(f"| {category} | {metrics[category]['count']:,} | {row['full_brier']:.12f} | "
                     f"{row['capped_brier']:.12f} |")
    lines.extend(["", f"整体：{counts['overall']:,}，Brier {metrics['overall']['brier']:.12f}。",
                  f"主层：{counts['main']:,}，Brier {metrics['main']['brier']:.12f}。",
                  f"结构性冷启动：{counts['structural_cold']:,}，Brier "
                  f"{metrics['structural_cold']['brier']:.12f}；capped 同层 "
                  f"解析参照 {capped_structural:.12f}，解析残差 {structural_difference:.3g}。",
                  f"旧合成报告按事件逐项累加为 {old_structural_summary:.12f}，"
                  "其末位汇总误差不作为门限。", "",
                  f"历史 0 层同值门：{cold_layer_pass}；后四层更低且不同：{historical_layers_pass}；"
                  f"结构性冷启动同值：{structural_pass}；计数与加权还原：{counts_pass}。",
                  f"门 1c 总判定：{'通过' if passed else '未通过，停止后续 refit'}。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"checks": report["checks"], "comparison_to_capped": comparisons,
                      "structural_cold_brier": metrics["structural_cold"]["brier"]},
                     ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError("gate 1c failed; see report.json for exact strata and stop before refit")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
