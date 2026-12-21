"""Paired cluster interval direction on a constructed student sample."""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.c11_baseline import bootstrap_intervals


class C11BaselineTests(unittest.TestCase):
    def test_paired_bootstrap_keeps_constant_minus_c11_sign(self):
        with tempfile.TemporaryDirectory() as directory:
            c11_path = Path(directory) / "c11.jsonl"
            constant_path = Path(directory) / "constant.jsonl"
            with c11_path.open("w", encoding="utf-8") as model, \
                 constant_path.open("w", encoding="utf-8") as baseline:
                for uid in (10, 11, 12):
                    model_levels = {name: {"count": 1, "squared_error_sum": 0.25}
                                    for name in ("main", "0")}
                    model_levels["overall"] = {"count": 2, "squared_error_sum": 0.50}
                    baseline_levels = {name: {"count": 1, "squared_error_sum": 0.10}
                                       for name in ("0", "2")}
                    baseline_levels["overall"] = {"count": 2, "squared_error_sum": 0.20}
                    baseline_levels.update({name: {"count": 0, "squared_error_sum": 0.0}
                                            for name in ("3-5", "6+")})
                    model.write(json.dumps({"student_id": uid, "outer_fold": 0,
                                            "levels": {"question": model_levels}}) + "\n")
                    baseline.write(json.dumps({"student_id": uid, "outer_fold": 0,
                                               "levels": {"question": baseline_levels}}) + "\n")
            result = bootstrap_intervals(c11_path, constant_path, repeats=100,
                                         seed=20261128, expected_students=3)
            for layer in ("overall", "main", "0"):
                for bound in result[layer]["delta_vs_constant_95"]:
                    self.assertAlmostEqual(bound, -0.15)


if __name__ == "__main__":
    unittest.main()
