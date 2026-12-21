"""Student-paired Brier inference for the frozen WO-09 A--E comparison.

``summarize_contrasts`` accepts one record per student::

    {"student_id": 17,
     "layers": {
         "overall": {"count": 120, "losses": {"A": 20.0, ..., "E": 19.0}},
         "main":    {"count":  30, "losses": {"A":  4.0, ..., "E":  3.8}},
         "0":       {"count":  50, "losses": {"A":  9.0, ..., "E":  8.9}},
     },
     "eligible_updates": 42,
     "jump_sums": {"A": 1.2, ..., "E": 0.8}}

Each loss is the sum of squared errors on exactly that layer's targets.
All five methods must be present, including A (the fixed refit baseline).
The same student indices are resampled for every layer and contrast.
The last two fields are optional together; they report aggregate state jumps
per eligible historical KC observation, separately from predictive decisions.
"""

from __future__ import annotations

from math import fsum, isfinite
from typing import Iterable, Mapping

import numpy as np


MODES = ("A", "B", "C", "D", "E")
LAYERS = ("overall", "main", "0")
SEED = 20261128
REPLICATES = 10_000
PRACTICAL_DELTA = 0.002
NONINFERIORITY_FLOOR = -0.001
UNCHANGED_TOLERANCE = 1e-12


def decide(main_lower: float, overall_lower: float) -> str:
    """Apply PROTOCOL.md §7 with strict lower-bound inequalities."""
    if main_lower > PRACTICAL_DELTA and overall_lower > NONINFERIORITY_FLOOR:
        return "预测改善"
    if overall_lower > NONINFERIORITY_FLOOR and main_lower > 0:
        return "预测不劣"
    return "未建立"


def _read_records(students: Iterable[Mapping]) -> tuple[list[int], dict, dict | None]:
    ids: list[int] = []
    values = {
        layer: {"count": [], **{mode: [] for mode in MODES}}
        for layer in LAYERS
    }
    seen = set()
    jump_values = None
    have_jumps = None
    for student in students:
        uid = student["student_id"]
        if uid in seen:
            raise ValueError(f"duplicate student_id {uid}")
        seen.add(uid)
        ids.append(uid)
        student_has_jumps = "eligible_updates" in student or "jump_sums" in student
        if student_has_jumps:
            if "eligible_updates" not in student or "jump_sums" not in student:
                raise ValueError(f"incomplete jump fields for student {uid}")
            if jump_values is None:
                jump_values = {"eligible_updates": [], **{mode: [] for mode in MODES}}
            eligible = student["eligible_updates"]
            if type(eligible) is not int or eligible < 0:
                raise ValueError(f"invalid eligible_updates for student {uid}")
            if set(student["jump_sums"]) != set(MODES):
                raise ValueError(f"A--E jump_sums required for student {uid}")
            jump_values["eligible_updates"].append(eligible)
            for mode in MODES:
                jump = float(student["jump_sums"][mode])
                if not isfinite(jump) or jump < 0:
                    raise ValueError(f"invalid {mode} jump sum for student {uid}")
                jump_values[mode].append(jump)
        if have_jumps is None:
            have_jumps = student_has_jumps
        elif student_has_jumps != have_jumps:
            raise ValueError("jump fields must be supplied for all students or none")
        for layer in LAYERS:
            entry = student["layers"][layer]
            count = entry["count"]
            if type(count) is not int or count < 0:
                raise ValueError(f"invalid target count for student {uid}/{layer}")
            values[layer]["count"].append(count)
            if set(entry["losses"]) != set(MODES):
                raise ValueError(f"A--E losses required for student {uid}/{layer}")
            for mode in MODES:
                loss = float(entry["losses"][mode])
                if not isfinite(loss) or loss < 0 or loss > count + 1e-9:
                    raise ValueError(f"invalid {mode} loss for student {uid}/{layer}")
                values[layer][mode].append(loss)
    if not ids:
        raise ValueError("no student records")
    if any(main > total for main, total in zip(
        values["main"]["count"], values["overall"]["count"]
    )):
        raise ValueError("main layer cannot contain more targets than overall")
    if any(main + cold > total for main, cold, total in zip(
        values["main"]["count"], values["0"]["count"],
        values["overall"]["count"]
    )):
        raise ValueError("main and zero-history layers must fit in overall")
    return ids, values, jump_values


def _interval(draws: np.ndarray) -> list[float]:
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def _point(losses: dict, count: list[int], lhs: str, rhs: str) -> float:
    denominator = sum(count)
    if not denominator:
        raise ValueError("layer has no targets")
    numerator = fsum(a - b for a, b in zip(losses[lhs], losses[rhs]))
    return numerator / denominator


def summarize_contrasts(
    students: Iterable[Mapping], *, replicates: int = REPLICATES,
    seed: int = SEED,
) -> dict:
    """Return paired cluster intervals and the frozen three-tier decision.

    A positive A−C is a C improvement. A positive E−C means C beats the
    frequency-matched random control. A positive D−C means C beats D.
    Students without main-layer targets are excluded only from main-layer
    student outcome proportions; they remain in the overall bootstrap.
    """
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    ids, values, jump_values = _read_records(students)
    n_students = len(ids)
    rng = np.random.default_rng(seed)
    result: dict = {
        "bootstrap": {"unit": "student", "replicates": replicates,
                      "seed": seed, "interval": "percentile_95"},
        "student_count": n_students,
        "layers": {},
    }
    # The same bootstrap indices pair all methods, contrasts and layers.
    raw_draws = {
        layer: {name: np.empty(replicates, dtype=np.float64)
                for name in ("A_minus_B", "A_minus_C", "A_minus_D", "A_minus_E",
                             "E_minus_C", "D_minus_C")}
        for layer in LAYERS
    }
    brier_draws = {
        layer: {mode: np.empty(replicates, dtype=np.float64) for mode in MODES}
        for layer in LAYERS
    }
    arrays = {
        layer: {key: np.asarray(vals, dtype=(np.int64 if key == "count" else np.float64))
                for key, vals in values[layer].items()}
        for layer in LAYERS
    }
    jump_draws = np.empty(replicates, dtype=np.float64) if jump_values else None
    jump_arrays = (
        {key: np.asarray(vals, dtype=(np.int64 if key == "eligible_updates" else np.float64))
         for key, vals in jump_values.items()}
        if jump_values else None
    )
    for start in range(0, replicates, 64):
        width = min(64, replicates - start)
        indices = rng.integers(0, n_students, size=(width, n_students))
        if jump_arrays is not None:
            eligible = jump_arrays["eligible_updates"][indices].sum(axis=1)
            if np.any(eligible == 0):
                raise ValueError("bootstrap sample has no eligible historical observations")
            jump_draws[start:start + width] = (
                (jump_arrays["A"] - jump_arrays["C"])[indices].sum(axis=1)
                / eligible
            )
        for layer in LAYERS:
            layer_arrays = arrays[layer]
            total = layer_arrays["count"][indices].sum(axis=1)
            if np.any(total == 0):
                raise ValueError(f"bootstrap sample has no {layer} targets")
            brier_draws[layer]["A"][start:start + width] = (
                layer_arrays["A"][indices].sum(axis=1) / total
            )
            for name, lhs, rhs in (
                ("A_minus_B", "A", "B"),
                ("A_minus_C", "A", "C"),
                ("A_minus_D", "A", "D"),
                ("A_minus_E", "A", "E"),
                ("E_minus_C", "E", "C"),
                ("D_minus_C", "D", "C"),
            ):
                paired_loss = layer_arrays[lhs] - layer_arrays[rhs]
                raw_draws[layer][name][start:start + width] = (
                    paired_loss[indices].sum(axis=1) / total
                )
            for mode in MODES[1:]:
                brier_draws[layer][mode][start:start + width] = (
                    brier_draws[layer]["A"][start:start + width]
                    - raw_draws[layer][f"A_minus_{mode}"][start:start + width]
                )
    for layer in LAYERS:
        count = values[layer]["count"]
        total = sum(count)
        if not total:
            raise ValueError(f"{layer} has no targets")
        losses = values[layer]
        briers = {mode: fsum(losses[mode]) / total for mode in MODES}
        contrasts = {}
        for name, lhs, rhs in (
            ("A_minus_B", "A", "B"),
            ("A_minus_C", "A", "C"),
            ("A_minus_D", "A", "D"),
            ("A_minus_E", "A", "E"),
            ("E_minus_C", "E", "C"),
            ("D_minus_C", "D", "C"),
        ):
            contrasts[name] = {
                "point": _point(losses, count, lhs, rhs),
                "interval_95": _interval(raw_draws[layer][name]),
            }
        result["layers"][layer] = {
            "count": total, "brier": briers,
            "brier_95": {mode: _interval(brier_draws[layer][mode]) for mode in MODES},
            "contrasts": contrasts,
        }

    main = result["layers"]["main"]["contrasts"]
    overall = result["layers"]["overall"]["contrasts"]
    main_lower = main["A_minus_C"]["interval_95"][0]
    overall_lower = overall["A_minus_C"]["interval_95"][0]
    result["decision"] = {
        "grade": decide(main_lower, overall_lower),
        "primary_main_delta_lower": main_lower,
        "overall_delta_lower": overall_lower,
        "practical_delta": PRACTICAL_DELTA,
        "noninferiority_floor": NONINFERIORITY_FLOOR,
    }

    c_delta = main["A_minus_C"]["point"]
    d_delta = main["A_minus_D"]["point"]
    e_vs_c = main["E_minus_C"]
    result["direction_checks"] = {
        "main_E_minus_C": e_vs_c,
        "main_A_minus_C": main["A_minus_C"],
        "main_A_minus_D": main["A_minus_D"],
        "E_minus_C_point_direction": (
            "C_lower_Brier" if e_vs_c["point"] > 0
            else "E_lower_Brier" if e_vs_c["point"] < 0 else "equal_point"
        ),
        "C_and_D_point_signs_opposite": c_delta * d_delta < 0,
        "explanatory_only": True,
    }

    improved = unchanged = worsened = no_main_targets = 0
    for count, a, c in zip(
        values["main"]["count"], values["main"]["A"], values["main"]["C"]
    ):
        if count == 0:
            no_main_targets += 1
            continue
        student_delta = (a - c) / count
        if student_delta > UNCHANGED_TOLERANCE:
            improved += 1
        elif student_delta < -UNCHANGED_TOLERANCE:
            worsened += 1
        else:
            unchanged += 1
    denominator = improved + unchanged + worsened
    result["main_student_outcomes"] = {
        "improved": improved, "unchanged": unchanged, "worsened": worsened,
        "without_main_targets": no_main_targets,
        "with_main_targets": denominator,
        "fractions": {
            "improved": improved / denominator,
            "unchanged": unchanged / denominator,
            "worsened": worsened / denominator,
        },
        "unchanged_tolerance_per_student_delta": UNCHANGED_TOLERANCE,
    }
    if jump_values is not None:
        eligible = sum(jump_values["eligible_updates"])
        if eligible == 0:
            raise ValueError("no eligible historical observations")
        per_update = {
            mode: fsum(jump_values[mode]) / eligible for mode in MODES
        }
        result["jump_stability"] = {
            "eligible_updates": eligible,
            "mean_jump_per_eligible_update": per_update,
            "A_minus_C": {
                "point": (fsum(jump_values["A"]) - fsum(jump_values["C"])) / eligible,
                "interval_95": _interval(jump_draws),
            },
            "separate_from_predictive_decision": True,
        }
    return result
