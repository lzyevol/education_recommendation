"""Synthetic checks of WO-C question alignment and paired inference."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.kc_prior_stats import (
    LAYERS, REPLICATES, SEED, frozen_baselines, paired_intervals,
)


def _students():
    baselines, candidates = {}, {}
    for uid in (5, 2, 8, 1, 3):
        baseline, candidate = {}, {}
        for layer in LAYERS:
            n = uid * (5 if layer == "overall" else 1)
            per_question = uid / 20
            baseline[layer] = {
                "count": n, "positive": n, "c11": 0.35 * n, "constant": 0.2 * n,
                "refit": per_question * n,
            }
            candidate[layer] = {
                "count": n, "positive": n, "squared_error_sum": (per_question - 0.02) * n,
            }
        baselines[uid] = {"outer_fold": uid % 5, "layers": baseline}
        candidates[uid] = {"outer_fold": uid % 5, "layers": candidate}
    return baselines, dict(reversed(candidates.items()))


class KCPriorStatsTests(unittest.TestCase):
    def test_paired_student_draws_pool_questions_and_use_frozen_order(self):
        self.assertEqual((REPLICATES, SEED), (10_000, 20261128))
        self.assertEqual(LAYERS, ("overall", "0", "1", "2", "3-5", "6+"))
        baseline, candidate = _students()
        result = paired_intervals(baseline, candidate, replicates=97)
        # Scalar reference with unequal cluster sizes. The paired gain is
        # constant despite wide intervals on the individual Brier scores.
        ids = np.array(list(baseline))
        rng = np.random.default_rng(SEED)
        draws = [rng.choice(ids, size=len(ids)) for _ in range(97)]
        refit = [sum(sample ** 2) / (20 * sum(sample)) for sample in draws]
        expected = np.quantile(refit, [0.025, 0.975])
        for layer in LAYERS:
            row = result[layer]
            self.assertEqual(row["count"], sum(ids) * (5 if layer == "overall" else 1))
            self.assertAlmostEqual(row["refit"]["brier"], sum(ids ** 2) / (20 * sum(ids)))
            np.testing.assert_allclose(row["refit"]["ci95"], expected)
            np.testing.assert_allclose(row["kc_prior"]["ci95"], expected - 0.02)
            np.testing.assert_allclose(row["constant"]["ci95"], [0.2, 0.2])
            np.testing.assert_allclose(row["c11"]["ci95"], [0.35, 0.35])
            self.assertAlmostEqual(row["improvement"], 0.02)
            np.testing.assert_allclose(row["improvement_ci95"], [0.02, 0.02])

    def test_unchanged_losses_produce_zero_paired_interval(self):
        baseline, candidate = _students()
        for uid, student in candidate.items():
            for layer, cell in student["layers"].items():
                cell["squared_error_sum"] = baseline[uid]["layers"][layer]["refit"]
        result = paired_intervals(baseline, candidate, replicates=12)
        for layer in LAYERS:
            self.assertEqual(result[layer]["improvement"], 0.0)
            self.assertEqual(result[layer]["improvement_ci95"], [0.0, 0.0])
            self.assertEqual(result[layer]["refit"], result[layer]["kc_prior"])

    def test_rejects_unpaired_or_invalid_candidate(self):
        for field in ("count", "positive", "squared_error_sum"):
            with self.subTest(field=field):
                baseline, candidate = _students()
                candidate[5]["layers"]["3-5"][field] = 0
                with self.assertRaises(ValueError):
                    paired_intervals(baseline, candidate, replicates=1)
        baseline, candidate = _students()
        candidate[5]["outer_fold"] = 1
        with self.assertRaisesRegex(ValueError, "fold"):
            paired_intervals(baseline, candidate, replicates=1)
        del candidate[5]
        with self.assertRaisesRegex(ValueError, "coverage"):
            paired_intervals(baseline, candidate, replicates=1)

    def test_frozen_read_rejects_duplicate_or_misaligned_students(self):
        _, candidate = _students()
        row = {"student_id": 5, "outer_fold": 0,
               "levels": {"question": candidate[5]["layers"]}}
        with tempfile.TemporaryDirectory() as tmp:
            paths = {model: Path(tmp) / model for model in ("refit", "c11", "constant")}
            for directory in paths.values():
                directory.mkdir()
                (directory / "student_sufficient_stats.jsonl").write_text(
                    json.dumps(row) + "\n", encoding="utf-8")
            constant = paths["constant"] / "student_sufficient_stats.jsonl"
            with patch("experiments.kc_prior_stats._DIRECTORIES", paths):
                constant.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    frozen_baselines()
                row["outer_fold"] = 2
                constant.write_text(json.dumps(row), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "outer fold"):
                    frozen_baselines()


if __name__ == "__main__":
    unittest.main()
