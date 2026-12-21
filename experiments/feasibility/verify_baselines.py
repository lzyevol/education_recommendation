"""Reproducible T05 smoke: compare B2/B3/B4 with B1 on dev Fold 0--3."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from experiments.feasibility.repair_baselines import (
    measure_normal_append,
    prepare,
    repair,
)
from experiments.feasibility.revision_baselines import (
    ReplayEvent,
    Revision,
    load_development_student,
)


ROOT = Path(__file__).resolve().parents[2]


def _difference(reference, candidate, scope: str) -> tuple[float, float, int]:
    if scope == "terminal":
        rows = [(reference.after.mastery, candidate.after.mastery,
                 reference.after.history_counts, candidate.after.history_counts)]
    else:
        if reference.after.kcs != candidate.after.kcs:
            raise AssertionError("KC universe differs")
        if tuple(t.event_id for t in reference.after.targets) != tuple(
                t.event_id for t in candidate.after.targets):
            raise AssertionError("target IDs differ")
        pairs = list(zip(reference.after.targets, candidate.after.targets,
                         strict=True))
        pairs.append((reference.after.terminal, candidate.after.terminal))
        rows = [(a.mastery, b.mastery, a.history_counts, b.history_counts)
                for a, b in pairs]
    differences = []
    for left, right, left_counts, right_counts in rows:
        if left_counts != right_counts:
            raise AssertionError("history counts differ")
        differences.extend(abs(a - b) for a, b in zip(left, right, strict=True))
    return (sum(differences) / len(differences) if differences else 0.0,
            max(differences, default=0.0), len(differences))


def verify(student_id: int, original_position: int) -> dict:
    events, outer_fold, params = load_development_student(student_id)
    if original_position not in range(len(events)):
        raise ValueError("revision position is outside the development history")
    source = events[original_position]
    appended = ReplayEvent(
        f"phase0:append:{student_id}:{len(events)}", student_id,
        source.question_id, source.kcs, 1, max(e.timestamp for e in events) + 1,
        len(events), "synthetic_normal_append", len(events), len(events),
    )
    cases = []
    for kind in ("modify", "revoke"):
        revision = Revision(kind, source.event_id,
                            1 - source.correct if kind == "modify" else None)
        for scope in ("all", "terminal"):
            runs = {}
            for mode in ("B1", "B2", "B3", "B4"):
                prepared = prepare(events, student_id=student_id, params=params,
                                   mode=mode, scope=scope)
                result = repair(prepared, revision)
                append = measure_normal_append(prepared, appended)
                runs[mode] = {
                    "build": asdict(prepared.build),
                    "repair": asdict(result.cost),
                    "normal_append": asdict(append),
                    "after_target_count": (len(result.after.targets)
                                           if scope == "all" else None),
                    "after_terminal_effective_position": (
                        result.after.terminal.effective_position
                        if scope == "all" else result.after.effective_position),
                }
                if mode != "B1":
                    mae, maximum, count = _difference(runs["B1_result"], result,
                                                      scope)
                    if maximum > 1e-12:
                        raise AssertionError(f"{kind}/{scope}/{mode}: {maximum}")
                    runs[mode]["mae_vs_b1"] = mae
                    runs[mode]["max_error_vs_b1"] = maximum
                    runs[mode]["states_compared"] = count
                else:
                    runs["B1_result"] = result
            del runs["B1_result"]
            cases.append({"kind": kind, "scope": scope, "modes": runs})
    return {
        "student_id": student_id,
        "source_folds": [0, 1, 2, 3],
        "outer_fold": outer_fold,
        "parameters": asdict(params),
        "event_count": len(events),
        "kc_count": len(set(kc for event in events for kc in event.kcs)),
        "revised_original_position": original_position,
        "revised_event_id": source.event_id,
        "checkpoint_interval": 16,
        "split_sha256": sha256((ROOT / "experiments/results/splits/folds.json").read_bytes()).hexdigest(),
        "refit_report_sha256": sha256((ROOT / "experiments/results/bkt_refit/report.json").read_bytes()).hexdigest(),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-id", type=int, default=0)
    parser.add_argument("--original-position", type=int, default=133)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = verify(args.student_id, args.original_position)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "student_id": args.student_id,
                      "cases": [(case["kind"], case["scope"]) for case in result["cases"]],
                      "maximum_error": max(
                          (case["modes"][mode]["max_error_vs_b1"]
                           for case in result["cases"]
                           for mode in ("B2", "B3", "B4")), default=0.0)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
