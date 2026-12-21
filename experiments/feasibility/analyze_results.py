"""Aggregate and validate the frozen Phase 0 T06 outputs without rerunning models."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "research" / "phase_0_auditable_memory"


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _distribution(values) -> dict[str, float]:
    series = pd.Series(values, dtype="float64")
    return {name: float(series.quantile(p, interpolation="linear"))
            for name, p in (("p25", .25), ("median", .5),
                            ("p75", .75), ("p95", .95))}


def _groups(frame: pd.DataFrame, *, value: str) -> list[dict]:
    output = []
    for regime in ("real", "synthetic"):
        regimes = [(None, frame[frame.regime == "real"])] if regime == "real" else [
            (n, frame[(frame.regime == "synthetic") & (frame.n == n)])
            for n in (1000, 10000)]
        for n, selected in regimes:
            for scope in ("all", "terminal"):
                for mode in ("B1", "B2", "B3", "B4"):
                    rows = selected[(selected.scope == scope) &
                                    (selected["mode"] == mode)]
                    if rows.empty:
                        raise AssertionError("missing method group")
                    output.append({
                        "regime": regime, "n": n, "scope": scope, "mode": mode,
                        "count": int(len(rows)),
                        "request_median_" + value: _distribution(rows[value]),
                        "bkt_updates": _distribution(rows.bkt_updates),
                        "replayed_events": _distribution(rows.replayed_events),
                    })
    return output


def run(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    run_manifest = json.loads((REPORT / "t06_run_manifest.json").read_text(encoding="utf-8"))
    correction = json.loads((REPORT / "t06_append_correction_manifest.json").read_text(encoding="utf-8"))
    for item in run_manifest["files"].values():
        if _hash(REPORT / item["path"]) != item["sha256"]:
            raise ValueError(f"T06 input hash mismatch: {item['path']}")
    for item in correction["files"].values():
        if _hash(REPORT / item["name"]) != item["sha256"]:
            raise ValueError(f"corrected append hash mismatch: {item['name']}")
    if correction["protocol_sha256"] != run_manifest["protocol_sha256"]:
        raise ValueError("protocol changed between T06 and append correction")
    if _hash(REPORT / "06_experiment_protocol.md") != run_manifest["protocol_sha256"]:
        raise ValueError("protocol changed after pre-registration")
    results = pd.read_csv(REPORT / "07_baseline_results.csv")
    build = pd.read_csv(REPORT / "t06_build_costs.csv")
    append = pd.read_csv(REPORT / "t06_append_corrected.csv")
    memory = pd.read_csv(REPORT / "t06_memory.csv")
    timing = pd.read_csv(REPORT / "t06_timing_raw.csv")
    if not (len(results), len(build), len(append), len(memory), len(timing)) == (
            960, 160, 160, 24, 8448):
        raise AssertionError("unexpected experiment row count")
    if results.case_id.nunique() != 120 or results.consistent_1e12.sum() != 960:
        raise AssertionError("request count or consistency pass count changed")
    if results.max_error_vs_b1.max() > 1e-12:
        raise AssertionError("state inconsistency")
    joined = build.merge(append, on=["sample_id", "regime", "n", "kc_count",
                                     "outer_fold", "length_bin", "kc_bin",
                                     "scope", "mode"], suffixes=("_old", ""),
                         validate="one_to_one")
    if len(joined) != 160:
        raise AssertionError("corrected normal append rows do not match builds")
    latency = _groups(results, value="median_ms")
    cost = []
    for regime in ("real", "synthetic"):
        regimes = [(None, joined[joined.regime == "real"])] if regime == "real" else [
            (n, joined[(joined.regime == "synthetic") & (joined.n == n)])
            for n in (1000, 10000)]
        for n, selected in regimes:
            for scope in ("all", "terminal"):
                for mode in ("B1", "B2", "B3", "B4"):
                    rows = selected[(selected.scope == scope) &
                                    (selected["mode"] == mode)]
                    cost.append({
                        "regime": regime, "n": n, "scope": scope, "mode": mode,
                        "count": int(len(rows)),
                        "build_ms": _distribution(rows.build_ms),
                        "serialized_storage_bytes": _distribution(rows.storage_total_bytes),
                        "normal_append_request_median_ms": _distribution(rows.median_ms),
                        "normal_append_updates": _distribution(rows.bkt_updates),
                        "normal_append_net_storage_bytes": _distribution(rows.net_storage_bytes),
                    })
    affected = []
    for regime in ("real", "synthetic"):
        rows = results[(results.regime == regime) &
                       (results.scope == "all") & (results["mode"] == "B1")]
        sums = {key: int(rows[key].sum()) for key in (
            "affected_hist", "N_hist", "affected_cur", "N_cur",
            "affected_all", "N_all", "affected_target_kc", "N_target_kc",
            "affected_pre_nonempty", "N_pre_nonempty",
            "affected_target_and_nonempty", "N_target_and_nonempty",
            "removed_targets")}
        affected.append({"regime": regime, "request_count": int(len(rows)),
                         **sums,
                         "affected_all_ratio": sums["affected_all"] / sums["N_all"],
                         "affected_hist_ratio": sums["affected_hist"] / sums["N_hist"],
                         "affected_cur_ratio": sums["affected_cur"] / sums["N_cur"],
                         "affected_target_kc_ratio": (
                             sums["affected_target_kc"] / sums["N_target_kc"]),
                         "affected_pre_nonempty_ratio": (
                             sums["affected_pre_nonempty"] / sums["N_pre_nonempty"]),
                         "affected_target_and_nonempty_ratio": (
                             sums["affected_target_and_nonempty"] /
                             sums["N_target_and_nonempty"]),
                         "zero_effect_requests": int((rows.affected_all == 0).sum())})
    b4_real = {(item["scope"], item["mode"]): item for item in latency
               if item["regime"] == "real" and item["n"] is None}
    terminal_p95 = b4_real[("terminal", "B4")]["request_median_median_ms"]["p95"]
    all_p95 = b4_real[("all", "B4")]["request_median_median_ms"]["p95"]
    gate = {
        "terminal_b4_p95_of_request_medians_ms": terminal_p95,
        "terminal_threshold_ms": 10.0,
        "all_b4_p95_of_request_medians_ms": all_p95,
        "all_threshold_ms": 50.0,
        "all_baselines_consistency_pass_rate": 1.0,
        "screening_g3_fail": terminal_p95 <= 10.0 and all_p95 <= 50.0,
        "threshold_status": "Phase 0 explanatory screening, not platform SLA",
    }
    frequency = []
    for scope in ("all", "terminal"):
        for mode in ("B1", "B2", "B3", "B4"):
            real_latency = next(item for item in latency if item["regime"] == "real"
                                and item["scope"] == scope and item["mode"] == mode)
            real_cost = next(item for item in cost if item["regime"] == "real"
                             and item["scope"] == scope and item["mode"] == mode)
            subset = joined[(joined.regime == "real") & (joined.scope == scope) &
                            (joined["mode"] == mode)]
            setup_per_event = float((subset.build_ms / subset.n).median())
            append_median = real_cost["normal_append_request_median_ms"]["median"]
            repair_median = real_latency["request_median_median_ms"]["median"]
            for rate in (0.0, .001, .01):
                frequency.append({
                    "scope": scope, "mode": mode,
                    "hypothetical_revision_per_normal_event": rate,
                    "setup_amortized_ms_per_event": setup_per_event,
                    "normal_append_median_ms": append_median,
                    "repair_median_ms": repair_median,
                    "estimated_total_ms_per_event": (
                        setup_per_event + append_median + rate * repair_median),
                })
    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_manifest_sha256": _hash(REPORT / "t06_run_manifest.json"),
        "append_correction_manifest_sha256": _hash(
            REPORT / "t06_append_correction_manifest.json"),
        "protocol_sha256": run_manifest["protocol_sha256"],
        "plan_sha256": run_manifest["plan_sha256"],
        "correctness": {
            "rows": int(len(results)), "requests": int(results.case_id.nunique()),
            "pass_rows": int(results.consistent_1e12.sum()),
            "max_error": float(results.max_error_vs_b1.max()),
        },
        "affected": affected,
        "latency": latency,
        "build_append_storage": cost,
        "memory": memory.to_dict(orient="records"),
        "g3_screen": gate,
        "hypothetical_frequency": frequency,
        "normal_append_erratum": (
            "Use t06_append_corrected.csv; initial t06_build_costs.csv "
            "normal_append_* timing columns include diagnostic pickle serialization "
            "and are invalid for maintenance latency."),
    }
    output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({"output": str(args.output),
                      "correctness": result["correctness"],
                      "g3_screen": result["g3_screen"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
