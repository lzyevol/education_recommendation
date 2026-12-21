"""Audit the frozen Phase A full-history refit before any five-arm comparison."""

from __future__ import annotations

import argparse
import csv
import json
from math import fsum
from pathlib import Path

from src.paths import PROJECT_ROOT


REFIT = PROJECT_ROOT / "experiments/results/bkt_refit_full/report.json"
UNREESTIMATED = PROJECT_ROOT / "experiments/results/phase_a_unreestimated_full/report.json"
CONSTANT = PROJECT_ROOT / "experiments/results/baselines/constant/report.json"
PREFIX = PROJECT_ROOT / "experiments/results/phase_a_step2_prefix_gate_verified/report.json"
OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_step2_audit"
LAYERS = ("0", "1", "2", "3-5", "6+")
DISPLAY = ("overall", "main", *LAYERS)
EXPECTED_TARGETS = 3_557_113
EXPECTED_STUDENTS = 11_563
TOLERANCE = 1e-12


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _profile_rows(report: dict) -> list[dict]:
    by_slip: dict[float, dict[int, dict]] = {}
    for row in report["profile_curve"]:
        slip = float(row["slip"])
        fold = int(row["outer_fold"])
        if fold in by_slip.setdefault(slip, {}):
            raise ValueError(f"duplicate profile entry for S={slip}, outer={fold}")
        by_slip[slip][fold] = row
    if sorted(by_slip) != sorted(report["slip_grid"]):
        raise ValueError("profile curve does not cover frozen S grid")
    result = []
    for slip, folds in sorted(by_slip.items()):
        if set(folds) != set(range(5)):
            raise ValueError(f"profile curve missing outer fold for S={slip}")
        n = sum(folds[fold]["targets"] for fold in range(5))
        pooled = fsum(folds[fold]["brier"] * folds[fold]["targets"]
                      for fold in range(5)) / n
        result.append({"slip": slip, "targets": n, "pooled_profile_brier": pooled,
                       **{f"outer_{fold}_brier": folds[fold]["brier"]
                          for fold in range(5)}})
    return result


def run(refit_path: Path = REFIT, unreestimated_path: Path = UNREESTIMATED,
        constant_path: Path = CONSTANT, prefix_path: Path = PREFIX,
        output: Path = OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    refit = _read(refit_path)
    unreestimated = _read(unreestimated_path)
    constant = _read(constant_path)
    prefix = _read(prefix_path)
    if not prefix["gate"]["passed"]:
        raise ValueError("corrected same-prefix gate did not pass")
    if (refit["history_mode"] != "full" or
            refit["split_sha256"] != unreestimated["split_sha256"] or
            refit["split_sha256"] != constant["split_sha256"] or
            refit["split_sha256"] != prefix["split_sha256"]):
        raise ValueError("full history mode or frozen split hash differs")
    expected_coverage = {"students": EXPECTED_STUDENTS,
                         "question_targets": EXPECTED_TARGETS,
                         "unique_student_ids": EXPECTED_STUDENTS}
    if refit["coverage"] != expected_coverage or unreestimated["coverage"] != expected_coverage:
        raise ValueError("outer student/target coverage differs")

    full_constant = refit["constant_metrics"]["question"]
    old_constant = constant["stratification"]["metrics"]["question"]["overall"]["brier"]
    constant_overall = full_constant["overall"]["brier"]
    constant_overall_pass = abs(constant_overall - old_constant) <= TOLERANCE
    gate2 = {}
    for layer in LAYERS:
        model = refit["metrics"]["question"][layer]
        baseline = full_constant[layer]
        if model["count"] != baseline["count"]:
            raise ValueError(f"full constant target mismatch for history {layer}")
        gate2[layer] = {"targets": model["count"],
                        "refit_brier": model["brier"],
                        "constant_brier": baseline["brier"],
                        "constant_minus_refit": baseline["brier"] - model["brier"],
                        "passed": model["brier"] < baseline["brier"]}
    gate2_pass = all(item["passed"] for item in gate2.values())

    table = {}
    for category in DISPLAY:
        model = refit["metrics"]["question"][category]
        other = unreestimated["metrics"]["question"][category]
        baseline = full_constant[category]
        if model["count"] != other["count"] or model["count"] != baseline["count"]:
            raise ValueError(f"full comparison target mismatch for {category}")
        model_ci = refit["bootstrap"]["vs_constant"][category]
        other_ci = unreestimated["bootstrap"]["vs_constant"][category]
        table[category] = {"targets": model["count"],
                           "refit_brier": model["brier"],
                           "refit_brier_95": model_ci["refit_brier_95"],
                           "unreestimated_brier": other["brier"],
                           "unreestimated_brier_95": other_ci["unreestimated_brier_95"],
                           "constant_brier": baseline["brier"],
                           "constant_minus_refit": baseline["brier"] - model["brier"],
                           "constant_minus_refit_95": model_ci["delta_vs_constant_95"]}
    main_count = table["main"]["targets"]
    main_share = main_count / EXPECTED_TARGETS
    if main_count != sum(table[layer]["targets"] for layer in ("2", "3-5", "6+")):
        raise ValueError("full main layer does not equal 2/3-5/6+ union")

    inner_slips = [inner["selected_slip"] for outer in refit["outer_parameters"]
                   for inner in outer["inner_folds"]]
    if len(inner_slips) != 15:
        raise ValueError("expected 5 outer × 3 inner selected slips")
    inner_range = max(inner_slips) - min(inner_slips)
    outer_slips = [outer["selected_slip"] for outer in refit["outer_parameters"]]
    profile = _profile_rows(refit)
    unstable = inner_range > 0.10
    gate3 = {"inner_selected_slips": inner_slips,
             "inner_selected_range": inner_range,
             "outer_selected_slips": outer_slips,
             "outer_selected_range": max(outer_slips) - min(outer_slips),
             "passed": not unstable,
             "unstable": unstable,
             "reporting": "fixed-S sensitivity table" if unstable else "profile Brier curve"}
    report = {"task": "Phase A step 2 full refit audit",
              "protocol": "PROTOCOL §9 v4 full student cumulative",
              "split_sha256": refit["split_sha256"],
              "source": {"refit": str(refit_path), "unreestimated": str(unreestimated_path),
                         "constant": str(constant_path), "prefix_gate": str(prefix_path)},
              "coverage": expected_coverage,
              "constant_overall": {"full": constant_overall,
                                   "frozen": old_constant,
                                   "tolerance": TOLERANCE,
                                   "passed": constant_overall_pass},
              "main_count": main_count, "main_share": main_share,
              "gate2": {"passed": gate2_pass, "layers": gate2},
              "gate3": gate3,
              "metrics": table,
              "profile_brier": profile,
              "unreestimated_role": "上界参考，不用于判定"}
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    profile_path = output / "profile_brier.csv"
    with profile_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(profile[0]))
        writer.writeheader()
        writer.writerows(profile)
    lines = ["# Phase A 步骤 2：full refit 审计", "",
             "同一 full 目标集合；未重估版为上界参考，不用于判定。",
             f"划分 SHA-256：`{refit['split_sha256']}`。", "",
             f"full 主层：{main_count:,} / {EXPECTED_TARGETS:,} = {main_share:.6%}。",
             f"full 同层训练常数整体 Brier {constant_overall:.12f}；"
             f"冻结常数整体 {old_constant:.12f}；相等门 {constant_overall_pass}。", "",
             "| full 层 | 目标 | 重估 Brier [95%] | 未重估 Brier [95%] | 常数 Brier | 常数−重估 ΔB [95%] |",
             "| --- | ---: | --- | --- | ---: | --- |"]
    for category in DISPLAY:
        row = table[category]
        model_ci = row["refit_brier_95"]
        other_ci = row["unreestimated_brier_95"]
        delta_ci = row["constant_minus_refit_95"]
        lines.append(f"| {category} | {row['targets']:,} | {row['refit_brier']:.6f} "
                     f"[{model_ci[0]:.6f}, {model_ci[1]:.6f}] | "
                     f"{row['unreestimated_brier']:.6f} "
                     f"[{other_ci[0]:.6f}, {other_ci[1]:.6f}] | "
                     f"{row['constant_brier']:.6f} | "
                     f"{row['constant_minus_refit']:.6f} "
                     f"[{delta_ci[0]:.6f}, {delta_ci[1]:.6f}] |")
    lines.extend(["", "## 门 2：逐层优于训练常数", "",
                  "；".join(f"{layer}: {'通过' if gate2[layer]['passed'] else '未通过'}"
                           for layer in LAYERS) + f"。总门：{gate2_pass}。", "",
                  "## 门 3：S profile 与折间稳定性", "",
                  f"15 个内层折选中 S：{inner_slips}；极差 {inner_range:.3f}。",
                  f"5 个外层折选中 S：{outer_slips}；极差 {gate3['outer_selected_range']:.3f}。",
                  f"按 {'固定 S 敏感性表' if unstable else 'profile Brier 曲线'} 报告；"
                  "逐点数据见 `profile_brier.csv`，图见 `../bkt_refit_full/profile_brier.png`。", "",
                  "| S | profile pooled Brier | 外层 0 | 外层 1 | 外层 2 | 外层 3 | 外层 4 |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in profile:
        lines.append(f"| {row['slip']:.3f} | {row['pooled_profile_brier']:.9f} | "
                     + " | ".join(f"{row[f'outer_{fold}_brier']:.9f}" for fold in range(5)) + " |")
    lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"constant_overall": report["constant_overall"],
                      "main_share": main_share, "gate2": report["gate2"],
                      "gate3": gate3}, ensure_ascii=False, indent=2), flush=True)
    if not constant_overall_pass:
        raise RuntimeError("full constant overall Brier differs from frozen overall; stop")
    if not gate2_pass:
        raise RuntimeError("gate 2 failed: at least one full refit layer is not better than constant; stop")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", type=Path, default=REFIT)
    parser.add_argument("--unreestimated", type=Path, default=UNREESTIMATED)
    parser.add_argument("--constant", type=Path, default=CONSTANT)
    parser.add_argument("--prefix", type=Path, default=PREFIX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.refit, args.unreestimated, args.constant, args.prefix, args.output)


if __name__ == "__main__":
    main()
