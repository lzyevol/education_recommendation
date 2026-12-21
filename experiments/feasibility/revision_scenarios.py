"""Freeze Fold 0--3 Phase 0 revision samples before measuring baselines."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from experiments.feasibility.revision_baselines import (
    ReplayEvent,
    load_frozen_parameters,
)
from experiments.reset_protocol import stream_interactions


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "data" / "raw" / "XES3G5M" / "question_level" /
          "train_valid_sequences_quelevel.csv")
SEED = 20261128
LENGTH_CUTS = (251, 332)  # measured on all 11,563 source-fold-0..3 students
KC_CUT = 138               # measured median student distinct-KC count


def development_profile() -> list[tuple[int, int, int]]:
    """Return (student ID, physical event count, distinct KC count)."""
    rows: list[tuple[int, int, int]] = []
    current = None
    count = 0
    kcs: set[int] = set()
    for event in stream_interactions(SOURCE, test_windows=False):
        if event.student_id != current:
            if current is not None:
                rows.append((current, count, len(kcs)))
            current, count, kcs = event.student_id, 0, set()
        count += 1
        kcs.update(event.kcs)
    if current is not None:
        rows.append((current, count, len(kcs)))
    return rows


def _bin(length: int, distinct_kcs: int) -> tuple[int, int]:
    length_group = 0 if length <= LENGTH_CUTS[0] else (
        1 if length <= LENGTH_CUTS[1] else 2)
    return length_group, 0 if distinct_kcs <= KC_CUT else 1


def _position(n: int, fraction: float) -> int:
    return int((n - 1) * fraction)


def make_plan(rows: list[tuple[int, int, int]]) -> dict:
    assignments, parameters = load_frozen_parameters()
    if len(rows) != 11563 or set(uid for uid, _, _ in rows) != set(assignments):
        raise ValueError("development profile is inconsistent with frozen split")
    cells: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    counts = Counter()
    for uid, n, k in rows:
        length_bin, kc_bin = _bin(n, k)
        counts[(length_bin, kc_bin)] += 1
        cells.setdefault((length_bin, kc_bin, assignments[uid]), []).append(
            (uid, n, k))
    rng = random.Random(SEED)
    selected = []
    for length_bin in range(3):
        for kc_bin in range(2):
            cell_index = length_bin * 2 + kc_bin
            for j in range(3):
                outer_fold = (cell_index + j) % 5
                pool = sorted(cells.get((length_bin, kc_bin, outer_fold), []))
                if not pool:
                    raise ValueError("empty length/KC/outer-fold sampling cell")
                uid, n, k = rng.choice(pool)
                selected.append({
                    "student_id": uid, "event_count": n,
                    "distinct_kcs": k, "outer_fold": outer_fold,
                    "length_bin": length_bin, "kc_bin": kc_bin,
                    "positions": {
                        "early": _position(n, 0.1),
                        "middle": _position(n, 0.5),
                        "late": _position(n, 0.9),
                    },
                })
    lengths = sorted(n for _, n, _ in rows)
    diversity = sorted(k for _, _, k in rows)
    def quantiles(values):
        return {label: values[int((len(values) - 1) * fraction)]
                for label, fraction in (("min", 0), ("p10", .1), ("p33", 1/3),
                                        ("median", .5), ("p67", 2/3),
                                        ("p90", .9), ("max", 1))}
    return {
        "seed": SEED,
        "source_folds": [0, 1, 2, 3],
        "outer_folds": [0, 1, 2, 3, 4],
        "student_count": len(rows),
        "length_profile": quantiles(lengths),
        "distinct_kc_profile": quantiles(diversity),
        "length_cuts_inclusive": list(LENGTH_CUTS),
        "kc_low_cut_inclusive": KC_CUT,
        "cell_counts": {f"length{a}_kc{b}": counts[(a, b)]
                        for a in range(3) for b in range(2)},
        "selected_students": selected,
        "real_revision_types": ["modify", "revoke"],
        "real_positions": ["early", "middle", "late"],
        "synthetic": {
            "lengths": [1000, 10000], "kc_count": 8,
            "outer_fold_parameter_row": 0,
            "multi_kc_every": 10,
            "correct_probability": 0.8,
            "positions": ["early", "middle", "late"],
            "revision_types": ["modify", "revoke"],
            "note": "仅作长序列压力测试；真实长学期数据才达到此规模。",
        },
        "parameters": {str(fold): {
            "initial_mastery": p.initial_mastery,
            "transition": p.transition, "guess": p.guess, "slip": p.slip,
        } for fold, p in parameters.items()},
        "split_sha256": sha256((ROOT / "experiments/results/splits/folds.json").read_bytes()).hexdigest(),
        "refit_report_sha256": sha256((ROOT / "experiments/results/bkt_refit/report.json").read_bytes()).hexdigest(),
        "scenario_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def load_selected(plan: dict) -> dict[int, tuple[ReplayEvent, ...]]:
    ids = {row["student_id"] for row in plan["selected_students"]}
    result: dict[int, list[ReplayEvent]] = {uid: [] for uid in ids}
    for item in stream_interactions(SOURCE, test_windows=False, student_ids=ids):
        events = result[item.student_id]
        source, row, source_position = item.event_id.removeprefix("xes3g5m:").rsplit(":", 2)
        events.append(ReplayEvent(
            item.event_id, item.student_id, item.question_id, item.kcs,
            item.correct, item.timestamp, len(events), source,
            int(row), int(source_position),
        ))
    for selected in plan["selected_students"]:
        uid = selected["student_id"]
        if len(result[uid]) != selected["event_count"]:
            raise ValueError(f"student {uid} event count changed after pre-registration")
        if len({kc for event in result[uid] for kc in event.kcs}) != selected["distinct_kcs"]:
            raise ValueError(f"student {uid} KC universe changed after pre-registration")
    return {uid: tuple(events) for uid, events in result.items()}


def synthetic_events(length: int) -> tuple[ReplayEvent, ...]:
    if length not in (1000, 10000):
        raise ValueError("only pre-registered synthetic lengths are allowed")
    rng = random.Random(SEED + length)
    result = []
    for i in range(length):
        first = i % 8
        kcs = (first, (first + 3) % 8) if i % 10 == 0 else (first,)
        result.append(ReplayEvent(
            f"phase0:synthetic:{length}:{i}", 900000 + length,
            10000 + i % 500, kcs, int(rng.random() < .8),
            1700000000000 + 1000 * i, i, "synthetic_long_sequence", i, i,
        ))
    return tuple(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-output", type=Path, required=True)
    args = parser.parse_args()
    if args.plan_output.exists():
        raise FileExistsError(args.plan_output)
    plan = make_plan(development_profile())
    args.plan_output.parent.mkdir(parents=True, exist_ok=True)
    args.plan_output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
    print(json.dumps({"output": str(args.plan_output),
                      "student_count": plan["student_count"],
                      "selected": len(plan["selected_students"]),
                      "cell_counts": plan["cell_counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
