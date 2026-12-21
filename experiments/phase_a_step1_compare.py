"""Phase A gate 1b: compare a new capped five-arm replay with frozen results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.paths import PROJECT_ROOT


FROZEN = PROJECT_ROOT / "experiments/results/evidence_v2/report.json"
RERUN = PROJECT_ROOT / "experiments/results/phase_a_step1_capped_replay/report.json"
OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_step1_audit"
REGRESSION = PROJECT_ROOT / "experiments/results/reset_protocol_regression.json"
CATEGORIES = ("overall", "main", "with_history", "0", "1", "2", "3-5", "6+")
MODES = ("A", "B", "C", "D", "E")


def _note_difference(findings: dict, detail: dict) -> None:
    if findings["first_difference"] is None:
        findings["first_difference"] = detail


def _compare(old: object, new: object, path: str, findings: dict) -> None:
    if type(old) is not type(new):
        _note_difference(findings, {"path": path, "old": old, "new": new})
        return
    if isinstance(old, dict):
        if old.keys() != new.keys():
            _note_difference(findings, {"path": path,
                "old_keys": sorted(old), "new_keys": sorted(new)})
            return
        for key in old:
            _compare(old[key], new[key], f"{path}.{key}", findings)
    elif isinstance(old, list):
        if len(old) != len(new):
            _note_difference(findings, {"path": path,
                "old_length": len(old), "new_length": len(new)})
            return
        for index, (a, b) in enumerate(zip(old, new)):
            _compare(a, b, f"{path}[{index}]", findings)
    elif isinstance(old, (int, float)) and not isinstance(old, bool):
        difference = abs(old - new)
        findings["max_numeric_difference"] = max(findings["max_numeric_difference"], difference)
        findings["numeric_values_compared"] += 1
        if difference > 1e-12:
            _note_difference(findings, {"path": path, "old": old,
                "new": new, "absolute_difference": difference})
    elif old != new:
        _note_difference(findings, {"path": path, "old": old, "new": new})


def run(frozen: Path = FROZEN, rerun: Path = RERUN, output: Path = OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError(f"result directory already exists: {output}")
    old = json.loads(frozen.read_text(encoding="utf-8"))
    new = json.loads(rerun.read_text(encoding="utf-8"))
    regression = json.loads(REGRESSION.read_text(encoding="utf-8"))
    findings = {"max_numeric_difference": 0.0, "numeric_values_compared": 0,
                "first_difference": None}
    for key in ("metrics", "triggers", "bootstrap", "gates"):
        _compare(old[key], new[key], key, findings)
    brier = {mode: new["metrics"]["question"]["main"][mode]["brier"]
             for mode in MODES}
    main_deltas = new["bootstrap"]["layers"]["main"]["contrasts"]
    passed = (findings["first_difference"] is None and
              findings["max_numeric_difference"] <= 1e-12 and
              regression["passed"] and
              regression["max_absolute_probability_difference"] == 0.0)
    report = {"task": "Phase A step 1 gate 1b", "passed": passed,
              "tolerance": 1e-12, "frozen_report": str(frozen),
              "rerun_report": str(rerun), "regression_file": str(REGRESSION),
              "regression_targets": regression["target_count_compared"],
              "regression_max_probability_difference": regression["max_absolute_probability_difference"],
              "main_brier": brier, "main_deltas": main_deltas,
              "categories": list(CATEGORIES), "modes": list(MODES), **findings}
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    lines = ["# Phase A 步骤 1：门 1b", "",
             f"回归目标 {report['regression_targets']:,}，最大概率差 "
             f"{report['regression_max_probability_difference']}。",
             f"五组重跑与冻结报告比较 {report['numeric_values_compared']:,} 个数值；"
             f"最大绝对差 {report['max_numeric_difference']}，容差 1e-12。", "",
             "| 组 | 主层 Brier |", "| --- | ---: |"]
    lines.extend(f"| {mode} | {brier[mode]:.12f} |" for mode in MODES)
    lines.extend(["", f"通过：{passed}。", ""])
    if findings["first_difference"] is not None:
        lines.append("首个不一致：" + json.dumps(findings["first_difference"], ensure_ascii=False))
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    if not passed:
        raise RuntimeError(f"gate 1b failed: {findings['first_difference']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--rerun", type=Path, default=RERUN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = run(args.frozen, args.rerun, args.output)
    print(json.dumps({key: report[key] for key in (
        "passed", "numeric_values_compared", "max_numeric_difference", "main_brier")},
        ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
