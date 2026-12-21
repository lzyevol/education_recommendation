"""WO-C: paired question-level Brier estimates on the frozen capped folds."""

import json
from math import fsum, isclose
from numbers import Integral

import numpy as np

from experiments.c11_baseline import BOOTSTRAP_REPLICATES as REPLICATES, SEED
from experiments.c11_baseline import OUTPUT as C11_OUTPUT
from experiments.constant_baseline import OUTPUT as CONSTANT_OUTPUT
from experiments.constant_strata import LAYERS as HISTORY_LAYERS
from src.paths import PROJECT_ROOT


LAYERS = ("overall", *HISTORY_LAYERS)
MODELS = ("c11", "constant", "refit", "kc_prior")
# Keep the refit file's student order, as in WO-06 bootstrap_intervals.
_DIRECTORIES = {
    "refit": PROJECT_ROOT / "experiments/results/bkt_refit",
    "c11": C11_OUTPUT,
    "constant": CONSTANT_OUTPUT,
}


def _check_cells(uid, cells):
    for layer in LAYERS:
        cell = cells[layer]
        n, positives = cell["count"], cell["positive"]
        if (not isinstance(n, Integral) or not isinstance(positives, Integral)
                or not 0 <= positives <= n or not 0 <= cell["squared_error_sum"] <= n):
            raise ValueError(f"invalid question statistics for student {uid}/{layer}")
    for key in ("count", "positive", "squared_error_sum"):
        summed = fsum(cells[layer][key] for layer in HISTORY_LAYERS)
        if not isclose(summed, cells["overall"][key], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{key} does not sum to overall for student {uid}")


def _check_pair(uid, baseline, fold, cells):
    if baseline["outer_fold"] != fold:
        raise ValueError(f"outer fold differs for student {uid}")
    for layer in LAYERS:
        reference, cell = baseline["layers"][layer], cells[layer]
        if any(reference[key] != cell[key] for key in ("count", "positive")):
            raise ValueError(f"question targets differ for student {uid}/{layer}")


def frozen_baselines() -> dict:
    """Join capped question counts, positives and three loss sums by student."""
    students = {}
    for model, directory in _DIRECTORIES.items():
        seen = set()
        with (directory / "student_sufficient_stats.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                uid, fold = row["student_id"], row["outer_fold"]
                if type(uid) is not int:
                    raise ValueError(f"invalid {model} student id {uid}")
                if uid in seen:
                    raise ValueError(f"duplicate {model} student {uid}")
                seen.add(uid)
                cells = row["levels"]["question"]
                _check_cells(uid, cells)
                if model == "refit":
                    students[uid] = {"outer_fold": fold, "layers": {
                        layer: {key: cells[layer][key] for key in ("count", "positive")}
                        for layer in LAYERS
                    }}
                elif uid not in students:
                    raise ValueError(f"unknown {model} student {uid}")
                else:
                    _check_pair(uid, students[uid], fold, cells)
                for layer in LAYERS:
                    students[uid]["layers"][layer][model] = cells[layer]["squared_error_sum"]
        if seen != students.keys():
            raise ValueError(f"{model} student coverage differs from refit")
    targets = sum(row["layers"]["overall"]["count"] for row in students.values())
    if (len(students), targets) != (11563, 3557113):
        raise ValueError("frozen capped student or question coverage differs")
    return students


def paired_intervals(baselines: dict, kc_stats: dict, *,
                     replicates: int = REPLICATES, seed: int = SEED) -> dict:
    """Use one student draw for every layer and model, pooling question losses.

    kc_stats[uid] contains outer_fold and layers. Each layer gives count,
    positive and squared_error_sum. Improvement is refit Brier minus KC Brier.
    """
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if not baselines or baselines.keys() != kc_stats.keys():
        raise ValueError("student coverage differs or is empty")
    for uid, baseline in baselines.items():
        candidate = kc_stats[uid]
        _check_pair(uid, baseline, candidate["outer_fold"], candidate["layers"])
        _check_cells(uid, candidate["layers"])

    # Preserve WO-06's draw order, weighting and percentile interpolation.
    size = len(baselines)
    counts, losses, draws = {}, {}, {}
    for layer in LAYERS:
        cells = [student["layers"][layer] for student in baselines.values()]
        counts[layer] = np.array([cell["count"] for cell in cells], dtype=np.int64)
        losses[layer] = {name: np.array([cell[name] for cell in cells], dtype=np.float64)
                         for name in _DIRECTORIES}
        losses[layer]["kc_prior"] = np.array([
            kc_stats[uid]["layers"][layer]["squared_error_sum"] for uid in baselines
        ], dtype=np.float64)
        draws[layer] = {name: np.empty(replicates) for name in MODELS}

    rng = np.random.default_rng(seed)
    for start in range(0, replicates, 64):
        width = min(64, replicates - start)
        indices = rng.integers(0, size, size=(width, size))
        for layer in LAYERS:
            denominator = counts[layer][indices].sum(axis=1)
            if np.any(denominator == 0):
                raise ValueError(f"bootstrap sample has no {layer} targets")
            for name, values in losses[layer].items():
                draws[layer][name][start:start + width] = values[indices].sum(axis=1) / denominator

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    result = {}
    for layer in LAYERS:
        count = int(counts[layer].sum())
        row = {"count": count}
        for name in MODELS:
            row[name] = {"brier": fsum(losses[layer][name]) / count,
                         "ci95": interval(draws[layer][name])}
        row["improvement"] = row["refit"]["brier"] - row["kc_prior"]["brier"]
        row["improvement_ci95"] = interval(draws[layer]["refit"] - draws[layer]["kc_prior"])
        result[layer] = row
    return result
