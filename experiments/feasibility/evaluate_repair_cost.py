"""Run the frozen Phase 0 Modify/Revoke protocol on development and synthetic histories."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from experiments.feasibility.repair_baselines import (
    CHECKPOINT_INTERVAL,
    measure_normal_append,
    measure_peak_traced_bytes,
    prepare,
    repair,
)
from experiments.feasibility.revision_baselines import ReplayEvent, Revision
from experiments.feasibility.revision_scenarios import load_selected, synthetic_events
from src.knowledge.estimator import BKTParameters


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "research" / "phase_0_auditable_memory"
PLAN = REPORT / "06_sample_plan.json"
EXPECTED_PLAN_SHA256 = "13b65b721105cd4ff114c3051fe99996266cb00e66dde89b3e93db62432f8180"
MODES = ("B1", "B2", "B3", "B4")
SCOPES = ("all", "terminal")
QUANTILES = (("p25", .25), ("median", .5), ("p75", .75), ("p95", .95))


def quantile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty timing sample")
    x = (len(ordered) - 1) * p
    low = int(x)
    high = min(len(ordered) - 1, low + 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (x - low)


def summary_ms(samples_ns: list[int]) -> dict[str, float]:
    values = [value / 1_000_000 for value in samples_ns]
    return {name + "_ms": quantile(values, p) for name, p in QUANTILES}


def _full_states(snapshot):
    return {target.event_id: target for target in snapshot.targets}


def compare(reference, candidate, scope: str) -> tuple[float, float, int]:
    if scope == "terminal":
        if reference.after.event_id != candidate.after.event_id:
            raise AssertionError("terminal ID mismatch")
        pairs = [(reference.after, candidate.after)]
    else:
        if reference.after.kcs != candidate.after.kcs:
            raise AssertionError("KC universe mismatch")
        reference_targets = _full_states(reference.after)
        candidate_targets = _full_states(candidate.after)
        if set(reference_targets) != set(candidate_targets):
            raise AssertionError("target ID domain mismatch")
        pairs = [(reference_targets[event_id], candidate_targets[event_id])
                 for event_id in reference_targets]
        pairs.append((reference.after.terminal, candidate.after.terminal))
    count = 0
    total = maximum = 0.0
    for left, right in pairs:
        if left.effective_position != right.effective_position:
            raise AssertionError("effective target position mismatch")
        if left.history_counts != right.history_counts:
            raise AssertionError("history count mismatch")
        for a, b in zip(left.mastery, right.mastery, strict=True):
            error = abs(a - b)
            total += error
            maximum = max(maximum, error)
            count += 1
    return total / count if count else 0.0, maximum, count


def affected(before, after, source_id: str) -> dict[str, int | float]:
    old = _full_states(before)
    new = _full_states(after)
    if set(new) != set(old) - ({source_id} if source_id not in new else set()):
        raise AssertionError("revision survivor domain mismatch")
    cols = before.kcs
    result = {
        "N_hist": 0, "affected_hist": 0,
        "N_cur": 0, "affected_cur": 0,
        "N_target_kc": 0, "affected_target_kc": 0,
        "N_pre_nonempty": 0, "affected_pre_nonempty": 0,
        "N_target_and_nonempty": 0, "affected_target_and_nonempty": 0,
    }
    original_events = {event.event_id: event for event in before.events}
    for event_id, target_after in new.items():
        target_before = old[event_id]
        event_kcs = set(original_events[event_id].kcs)
        for col, kc in enumerate(cols):
            changed = abs(target_after.mastery[col] -
                          target_before.mastery[col]) > 1e-9
            nonempty = target_before.history_counts[col] > 0
            related = kc in event_kcs
            result["N_hist"] += 1
            result["affected_hist"] += int(changed)
            if related:
                result["N_target_kc"] += 1
                result["affected_target_kc"] += int(changed)
            if nonempty:
                result["N_pre_nonempty"] += 1
                result["affected_pre_nonempty"] += int(changed)
            if related and nonempty:
                result["N_target_and_nonempty"] += 1
                result["affected_target_and_nonempty"] += int(changed)
    for a, b in zip(before.terminal.mastery, after.terminal.mastery, strict=True):
        result["N_cur"] += 1
        result["affected_cur"] += int(abs(a - b) > 1e-9)
    result["N_all"] = result["N_hist"] + result["N_cur"]
    result["affected_all"] = result["affected_hist"] + result["affected_cur"]
    result["affected_all_ratio"] = (
        result["affected_all"] / result["N_all"]
        if result["N_all"] else None)
    result["removed_targets"] = len(old) - len(new)
    return result


def _timed(call, repeats: int) -> tuple[object, list[int]]:
    call()  # warm-up, excluded
    samples = []
    last = None
    for _ in range(repeats):
        started = perf_counter_ns()
        last = call()
        samples.append(perf_counter_ns() - started)
    return last, samples


def _synthetic_append(events: tuple[ReplayEvent, ...]) -> ReplayEvent:
    first = events[-1]
    n = len(events)
    return ReplayEvent(
        f"phase0:normal_append:{first.student_id}:{n}", first.student_id,
        first.question_id, first.kcs, 1,
        max(event.timestamp for event in events) + 1,
        n, "synthetic_normal_append", n, n,
    )


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    fields = list(rows[0])
    for row in rows:
        if set(row) != set(fields):
            raise ValueError(f"inconsistent columns for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _samples(plan: dict) -> list[dict]:
    selected = load_selected(plan)
    result = []
    for row in plan["selected_students"]:
        uid = row["student_id"]
        result.append({
            "sample_id": f"real_{uid}", "regime": "real", "events": selected[uid],
            "outer_fold": row["outer_fold"], "length_bin": row["length_bin"],
            "kc_bin": row["kc_bin"], "positions": row["positions"],
            "repeats": 9,
        })
    for n in plan["synthetic"]["lengths"]:
        events = synthetic_events(n)
        result.append({
            "sample_id": f"synthetic_{n}", "regime": "synthetic",
            "events": events, "outer_fold": 0,
            "length_bin": None, "kc_bin": None,
            "positions": {label: int((n - 1) * fraction)
                          for label, fraction in (("early", .1),
                                                  ("middle", .5),
                                                  ("late", .9))},
            "repeats": 7,
        })
    return result


def run(output: Path) -> dict:
    if CHECKPOINT_INTERVAL != 16:
        raise ValueError("checkpoint interval changed after pre-registration")
    if sha256(PLAN.read_bytes()).hexdigest() != EXPECTED_PLAN_SHA256:
        raise ValueError("sample plan hash differs from pre-registration")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    scenario_source = ROOT / "experiments/feasibility/revision_scenarios.py"
    if sha256(scenario_source.read_bytes()).hexdigest() != plan["scenario_code_sha256"]:
        raise ValueError("sample-generator code changed after pre-registration")
    for relative, key in (("experiments/results/splits/folds.json", "split_sha256"),
                          ("experiments/results/bkt_refit/report.json", "refit_report_sha256")):
        if sha256((ROOT / relative).read_bytes()).hexdigest() != plan[key]:
            raise ValueError(f"frozen source changed: {relative}")
    samples = _samples(plan)
    results: list[dict] = []
    timing_raw: list[dict] = []
    build_rows: list[dict] = []
    memory_rows: list[dict] = []
    representative_real = min((item for item in samples if item["regime"] == "real"),
                              key=lambda item: (abs(len(item["events"]) - 286),
                                                item["sample_id"]))
    for sample in samples:
        sample_id = sample["sample_id"]
        events = sample["events"]
        n = len(events)
        fold = sample["outer_fold"]
        p = plan["parameters"][str(fold)]
        params = BKTParameters(p["initial_mastery"], p["transition"],
                               p["guess"], p["slip"])
        append_event = _synthetic_append(events)
        affected_by_case = {}
        print(f"sample {sample_id} n={n} k={len(set(kc for e in events for kc in e.kcs))}",
              flush=True)
        for scope in SCOPES:
            prepared = {mode: prepare(events, student_id=events[0].student_id,
                                      params=params, mode=mode, scope=scope)
                        for mode in MODES}
            for mode in MODES:
                built = prepared[mode]
                _, append_samples = _timed(
                    lambda built=built: measure_normal_append(built, append_event),
                    sample["repeats"])
                normal = measure_normal_append(built, append_event)
                build_rows.append({
                    "sample_id": sample_id, "regime": sample["regime"],
                    "n": n, "kc_count": len(built.before.kcs),
                    "outer_fold": fold, "length_bin": sample["length_bin"],
                    "kc_bin": sample["kc_bin"], "scope": scope, "mode": mode,
                    "build_ms": built.build.elapsed_ns / 1_000_000,
                    "storage_total_bytes": built.build.storage.total_bytes,
                    "storage_base_bytes": built.build.storage.base_state_bytes,
                    "storage_index_bytes": built.build.storage.index_bytes,
                    "storage_checkpoints_bytes": built.build.storage.checkpoint_bytes,
                    "checkpoint_count": built.build.storage.checkpoint_count,
                    "normal_append_history_events_examined": normal.history_events_examined,
                    "normal_append_bkt_updates": normal.bkt_updates,
                    "normal_append_net_storage_bytes": normal.added_serialized_bytes,
                    **{"normal_append_" + key: value
                       for key, value in summary_ms(append_samples).items()},
                })
            for label, position in sample["positions"].items():
                source = events[position]
                for kind in ("modify", "revoke"):
                    case_id = f"{sample_id}_{label}_{kind}"
                    revision = Revision(kind, source.event_id,
                                        1 - source.correct if kind == "modify" else None)
                    correctness = {mode: repair(prepared[mode], revision)
                                   for mode in MODES}
                    reference = correctness["B1"]
                    if scope == "all":
                        affected_by_case[case_id] = affected(
                            reference.before, reference.after, source.event_id)
                    case_rows = {}
                    for mode in MODES:
                        candidate = correctness[mode]
                        mae, maximum, states = compare(reference, candidate, scope)
                        if maximum > 1e-12:
                            raise AssertionError(f"{case_id}/{scope}/{mode}: {maximum}")
                        _, timing = _timed(
                            lambda mode=mode: repair(prepared[mode], revision),
                            sample["repeats"])
                        for rep, elapsed in enumerate(timing):
                            timing_raw.append({
                                "case_id": case_id, "sample_id": sample_id,
                                "regime": sample["regime"], "scope": scope,
                                "mode": mode, "replicate": rep,
                                "elapsed_ns": elapsed,
                            })
                        cost = candidate.cost
                        row = {
                            "case_id": case_id, "sample_id": sample_id,
                            "regime": sample["regime"], "n": n,
                            "kc_count": len(prepared[mode].before.kcs),
                            "outer_fold": fold,
                            "length_bin": sample["length_bin"],
                            "kc_bin": sample["kc_bin"],
                            "position_label": label,
                            "original_position": position,
                            "revision_kind": kind, "scope": scope,
                            "mode": mode, "checkpoint_interval": CHECKPOINT_INTERVAL,
                            "state_count": states, "mae_vs_b1": mae,
                            "max_error_vs_b1": maximum,
                            "consistent_1e12": int(maximum <= 1e-12),
                            "history_events_examined": cost.history_events_examined,
                            "replayed_events": cost.replayed_events,
                            "bkt_updates": cost.bkt_updates,
                            "vectors_recomputed": cost.target_vectors_recomputed,
                            "kc_states_recomputed": cost.kc_states_recomputed,
                            **summary_ms(timing),
                        }
                        case_rows[mode] = row
                    baseline = case_rows["B1"]
                    for mode, row in case_rows.items():
                        row["b1_updates_over_mode"] = (
                            baseline["bkt_updates"] / row["bkt_updates"]
                            if row["bkt_updates"] else None)
                        row["b1_replayed_over_mode"] = (
                            baseline["replayed_events"] / row["replayed_events"]
                            if row["replayed_events"] else None)
                        row["b1_median_time_over_mode"] = (
                            baseline["median_ms"] / row["median_ms"]
                            if row["median_ms"] else None)
                        row.update(affected_by_case[case_id])
                        results.append(row)
            # Measure allocations separately, on one representative real sample
            # and each synthetic length, using the pre-registered middle Modify.
            if sample is representative_real or sample["regime"] == "synthetic":
                source = events[sample["positions"]["middle"]]
                revision = Revision("modify", source.event_id, 1 - source.correct)
                for mode in MODES:
                    _, peak_repair = measure_peak_traced_bytes(
                        lambda mode=mode: repair(prepared[mode], revision))
                    gc.collect()
                    _, peak_build = measure_peak_traced_bytes(
                        lambda mode=mode: prepare(
                            events, student_id=events[0].student_id,
                            params=params, mode=mode, scope=scope))
                    memory_rows.append({
                        "sample_id": sample_id, "regime": sample["regime"],
                        "n": n, "scope": scope, "mode": mode,
                        "repair_incremental_peak_bytes": peak_repair,
                        "build_peak_bytes": peak_build,
                        "serialized_cache_bytes": prepared[mode].build.storage.total_bytes,
                    })
            del prepared
            gc.collect()
        print(f"completed {sample_id}", flush=True)
    expected_cases = (18 * 3 * 2 + 2 * 3 * 2)
    if len(results) != expected_cases * len(SCOPES) * len(MODES):
        raise AssertionError("unexpected result row count")
    paths = {
        "results": output / "07_baseline_results.csv",
        "timing": output / "t06_timing_raw.csv",
        "build": output / "t06_build_costs.csv",
        "memory": output / "t06_memory.csv",
        "manifest": output / "t06_run_manifest.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("T06 output already exists; refusing overwrite")
    output.mkdir(parents=True, exist_ok=True)
    _csv(paths["results"], results)
    _csv(paths["timing"], timing_raw)
    _csv(paths["build"], build_rows)
    _csv(paths["memory"], memory_rows)
    manifest = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "research/phase_0_auditable_memory/06_experiment_protocol.md",
        "protocol_sha256": sha256((REPORT / "06_experiment_protocol.md").read_bytes()).hexdigest(),
        "plan_sha256": EXPECTED_PLAN_SHA256,
        "seed": plan["seed"], "student_count": plan["student_count"],
        "real_sample_count": 18, "synthetic_sequence_count": 2,
        "revision_request_count": expected_cases,
        "result_rows": len(results), "timing_rows": len(timing_raw),
        "build_rows": len(build_rows), "memory_rows": len(memory_rows),
        "python": sys.version, "platform": platform.platform(),
        "code_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                        for path in (Path(__file__),
                                     ROOT / "experiments/feasibility/revision_baselines.py",
                                     ROOT / "experiments/feasibility/repair_baselines.py",
                                     ROOT / "experiments/feasibility/revision_scenarios.py")},
        "files": {key: {"path": path.name,
                        "sha256": sha256(path.read_bytes()).hexdigest()}
                  for key, path in paths.items() if key != "manifest"},
        "command": "python -B -m experiments.feasibility.evaluate_repair_cost --output research/phase_0_auditable_memory",
    }
    paths["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    print(json.dumps(run(args.output), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
