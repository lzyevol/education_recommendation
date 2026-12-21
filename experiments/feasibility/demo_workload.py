"""Re-run the frozen 108 event revisions without changing the Phase 0 domain.

The primary latency includes capped B4 repair and an atomic event correction
in cumulative memory. B4-only latency is also retained for the historical
Phase 0 comparison. Input loading, memory construction/copying and independent
correctness checks are outside the repair clock.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

from experiments.feasibility.evaluate_repair_cost import (
    EXPECTED_PLAN_SHA256, PLAN, ROOT, quantile,
)
from experiments.feasibility.repair_baselines import CHECKPOINT_INTERVAL
from experiments.feasibility.revision_baselines import Revision
from experiments.feasibility.repair import REPEATS, run_repair
from src.knowledge.estimator import BKTParameters


REFERENCE_P95_MS = 18.5934
EXPECTED_AFFECTED = 12690
EXPECTED_TOTAL = 4651146
DENOMINATOR = "请求 ×（幸存历史目标 × 全部观测 KC + END × 全部观测 KC）"


def load_workload_inputs(source=None):
    """Validate frozen inputs and obtain only the 18 development histories."""
    if CHECKPOINT_INTERVAL != 16:
        raise ValueError("frozen checkpoint interval changed")
    plan_hash = sha256(PLAN.read_bytes()).hexdigest()
    if plan_hash != EXPECTED_PLAN_SHA256:
        raise ValueError("frozen Phase 0 sample plan changed")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    hashes = {str(PLAN.relative_to(ROOT)).replace("\\", "/"): plan_hash}
    for relative, expected in (
        ("experiments/feasibility/revision_scenarios.py", plan["scenario_code_sha256"]),
        ("experiments/results/splits/folds.json", plan["split_sha256"]),
        ("experiments/results/bkt_refit/report.json", plan["refit_report_sha256"]),
    ):
        actual = sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"frozen input changed: {relative}")
        hashes[relative] = actual
    if source is None:
        from src.data.sources import create_source
        source = create_source("xes3g5m")
    rows = {item["student_id"]: item for item in plan["selected_students"]}
    grouped = {uid: [] for uid in rows}
    for event in source.iter_events(student_ids=set(rows), folds=set(plan["source_folds"])):
        if event.student_id not in grouped or event.fold not in plan["source_folds"]:
            raise ValueError("source ignored the frozen development filters")
        grouped[event.student_id].append(event)
    for uid, row in rows.items():
        events = grouped[uid]
        if len(events) != row["event_count"]:
            raise ValueError(f"student {uid} event count differs from frozen plan")
        if len({kc for event in events for kc in event.knowledge_point_ids}) != row["distinct_kcs"]:
            raise ValueError(f"student {uid} KC count differs from frozen plan")
    # This digest records the actual adapter output, including order and
    # provenance, so another machine can verify the exact 108-request input.
    from dataclasses import asdict
    serialized = json.dumps({str(uid): [asdict(event) for event in events]
                             for uid, events in sorted(grouped.items())},
                            sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    hashes["normalized_selected_events"] = sha256(serialized.encode("utf-8")).hexdigest()
    return plan, {uid: tuple(events) for uid, events in grouped.items()}, hashes


def run_workload(source=None):
    """Recompute all 108 frozen event requests; never read historical metrics."""
    plan, grouped, hashes = load_workload_inputs(source)
    rows = []
    for selected in plan["selected_students"]:
        uid = selected["student_id"]
        events = grouped[uid]
        p = plan["parameters"][str(selected["outer_fold"])]
        params = BKTParameters(p["initial_mastery"], p["transition"], p["guess"], p["slip"])
        for label in plan["real_positions"]:
            position = selected["positions"][label]
            target = events[position]
            for kind in plan["real_revision_types"]:
                revision = Revision(kind, target.event_id,
                                    1 - target.correct if kind == "modify" else None)
                row = run_repair(events, revision, params)
                for field in ("current_states", "impact_preview", "correction_chain"):
                    row.pop(field, None)
                row.update(case_id=f"real_{uid}_{label}_{kind}", position_label=label,
                           original_position=position, outer_fold=selected["outer_fold"])
                rows.append(row)
    return summarize_requests(rows, len(grouped), hashes)


def summarize_requests(rows, student_count, hashes):
    """Aggregate equal-weight request medians, never pooled timing trials."""
    changed = sum(row["affected_states"] for row in rows)
    total = sum(row["total_states"] for row in rows)
    if (len(rows), changed, total) != (108, EXPECTED_AFFECTED, EXPECTED_TOTAL):
        raise AssertionError(f"frozen workload reproduction differs: {len(rows)}, {changed}/{total}")
    result = {
        "request_count": len(rows), "student_count": student_count,
        "affected_states": changed, "total_states": total,
        "affected_ratio": changed / total,
        "affected_percent": 100 * changed / total,
        "denominator": DENOMINATOR,
        "max_abs_difference": max(row["max_abs_difference"] for row in rows),
        "consistency_pass": all(row["consistency_pass"] for row in rows),
        "affected_states_match": all((row["affected_states"], row["total_states"]) ==
                                     (row["independent_affected_states"], row["independent_total_states"])
                                     for row in rows),
        "timing_repeats": REPEATS, "warmups": 1,
        "timing_aggregation": "每请求热身后连续5次的中位数，再在108个请求间取median/p95；线性插值p×(N−1)",
        "timing_scope": "B4 capped全历史状态维护 + correct_event原子版本及证据链；构建、复制和正确性核验不计时",
        "historical_repeat_count": 9,
        "historical_b4_p95_ms": REFERENCE_P95_MS,
        "comparison_note": "同一108请求、状态域及分位聚合口径。本次5次/请求，Phase 0为9次。主耗时包含新增原子版本与逐KC重放链。B4单项与Phase 0计算范围一致。没有耗时相等容差。",
        "input_hashes": hashes,
        "python": sys.version, "platform": platform.platform(),
        "requests": rows,
    }
    for label, sample_key in (("repair", "repair_ms_samples"),
                              ("b4_projection", "b4_projection_ms_samples"),
                              ("event_version", "event_version_ms_samples")):
        if any(len(row[sample_key]) != REPEATS for row in rows):
            raise AssertionError("each request must have exactly five recorded trials")
        medians = [quantile(row[sample_key], .5) for row in rows]
        result[label + "_ms_median"] = quantile(medians, .5)
        result[label + "_ms_p95"] = quantile(medians, .95)
    result["p95_delta_from_phase0_ms"] = result["repair_ms_p95"] - REFERENCE_P95_MS
    result["b4_p95_delta_from_phase0_ms"] = result["b4_projection_ms_p95"] - REFERENCE_P95_MS
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("use a new output path; previous results are preserved")
    result = run_workload()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "requests"},
                     ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
