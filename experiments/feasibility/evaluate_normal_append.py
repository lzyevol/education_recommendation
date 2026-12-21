"""Correct T06 normal-append timing by excluding storage-audit serialization."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from experiments.feasibility.evaluate_repair_cost import (
    EXPECTED_PLAN_SHA256, MODES, PLAN, ROOT, SCOPES, _csv, _samples,
    _synthetic_append, summary_ms,
)
from experiments.feasibility.repair_baselines import measure_normal_append, prepare
from src.knowledge.estimator import BKTParameters


def run(output: Path) -> dict:
    if sha256(PLAN.read_bytes()).hexdigest() != EXPECTED_PLAN_SHA256:
        raise ValueError("sample plan changed")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    samples = _samples(plan)
    rows = []
    raw = []
    for sample in samples:
        events = sample["events"]
        p = plan["parameters"][str(sample["outer_fold"])]
        params = BKTParameters(p["initial_mastery"], p["transition"],
                               p["guess"], p["slip"])
        append_event = _synthetic_append(events)
        for scope in SCOPES:
            for mode in MODES:
                prepared = prepare(events, student_id=events[0].student_id,
                                   params=params, mode=mode, scope=scope)
                measure_normal_append(prepared, append_event)  # warm-up
                trials = [measure_normal_append(prepared, append_event)
                          for _ in range(sample["repeats"])]
                if any(trial.new_kc for trial in trials):
                    raise AssertionError("pre-registered normal append added a KC")
                reference = trials[0]
                if any((trial.history_events_examined, trial.bkt_updates,
                        trial.added_serialized_bytes) !=
                       (reference.history_events_examined, reference.bkt_updates,
                        reference.added_serialized_bytes)
                       for trial in trials):
                    raise AssertionError("normal append counters vary on identical input")
                for rep, trial in enumerate(trials):
                    raw.append({
                        "sample_id": sample["sample_id"], "regime": sample["regime"],
                        "scope": scope, "mode": mode, "replicate": rep,
                        "maintenance_elapsed_ns": trial.elapsed_ns,
                    })
                rows.append({
                    "sample_id": sample["sample_id"], "regime": sample["regime"],
                    "n": len(events), "kc_count": len(prepared.before.kcs),
                    "outer_fold": sample["outer_fold"],
                    "length_bin": sample["length_bin"],
                    "kc_bin": sample["kc_bin"], "scope": scope, "mode": mode,
                    "history_events_examined": reference.history_events_examined,
                    "bkt_updates": reference.bkt_updates,
                    "net_storage_bytes": reference.added_serialized_bytes,
                    **summary_ms([trial.elapsed_ns for trial in trials]),
                })
        print(f"append corrected {sample['sample_id']}", flush=True)
    if len(rows) != 160:
        raise AssertionError("expected 20 samples x 2 scopes x 4 baselines")
    paths = {
        "summary": output / "t06_append_corrected.csv",
        "raw": output / "t06_append_raw.csv",
        "manifest": output / "t06_append_correction_manifest.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("corrected append output already exists")
    output.mkdir(parents=True, exist_ok=True)
    _csv(paths["summary"], rows)
    _csv(paths["raw"], raw)
    manifest = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "reason": "Initial T06 normal-append outer timer included diagnostic pickle storage serialization; the maintenance timer inside AppendCost stops before that diagnostic work.",
        "metric": "AppendCost.elapsed_ns includes live event append, ID index update, state and cache maintenance; excludes fixture cloning and serialized-size audit.",
        "protocol_sha256": sha256((output / "06_experiment_protocol.md").read_bytes()).hexdigest(),
        "plan_sha256": EXPECTED_PLAN_SHA256,
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "prior_build_file_sha256": sha256((output / "t06_build_costs.csv").read_bytes()).hexdigest(),
        "row_count": len(rows), "raw_trial_count": len(raw),
        "files": {key: {"name": path.name,
                        "sha256": sha256(path.read_bytes()).hexdigest()}
                  for key, path in paths.items() if key != "manifest"},
        "command": "python -B -m experiments.feasibility.evaluate_normal_append --output research/phase_0_auditable_memory",
    }
    paths["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
