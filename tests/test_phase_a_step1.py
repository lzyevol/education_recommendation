"""Focused tests for the Phase A exact cold-prefix comparison."""

import unittest

from experiments.phase_a_gate1c import _structural_cold_check
from experiments.phase_a_step1 import (
    C11, ColdPredictionMismatch, _probability_difference, compare_student,
)
from experiments.reset_protocol import Interaction, score_sequence


class PhaseAStep1Tests(unittest.TestCase):
    def test_structural_cold_uses_analytic_reference_not_old_sum_order(self):
        n, positive, p = 4, 3, 0.425
        analytic = (positive * (1 - p) ** 2 + (n - positive) * p ** 2) / n
        metric = {"count": n, "positive": positive, "brier": analytic + 5e-13}
        gate1 = {"passed": True, "max_absolute_probability_difference": 0.0,
                 "cold_target_count_compared": n}
        reference, difference, passed = _structural_cold_check(metric, gate1)
        self.assertTrue(passed)
        self.assertEqual(reference, analytic)
        self.assertLess(abs(difference), 1e-12)
        self.assertGreater(abs(metric["brier"] - (analytic - 8.78e-12)), 1e-12)

    def test_full_c11_prefix_matches_capped_with_multi_kc_history(self):
        events = [Interaction(f"e:{i}", 7, i, (3, 4), i % 2, 100 + i)
                  for i in range(205)]
        count, cold_count, difference = compare_student(events)
        self.assertEqual((count, cold_count, difference), (205, 200, 0.0))
        full = list(score_sequence(events, C11, history_mode="full"))
        self.assertEqual(full[200]["min_history"], 200)

    def test_first_probability_mismatch_reports_event_and_difference(self):
        row = {"event_id": "e:17", "student_id": 7, "question_id": 17,
               "knowledge_point_ids": (3, 4), "correct": 1,
               "sequence_position": 17, "prediction": 0.425,
               "kc_predictions": (0.425, 0.425)}
        altered = {**row, "kc_predictions": (0.425, 0.426)}
        difference = _probability_difference(row, altered)
        self.assertEqual(difference["event_id"], "e:17")
        self.assertEqual(difference["field"], "kc[1]")
        self.assertAlmostEqual(difference["absolute_difference"], 0.001)
        with self.assertRaisesRegex(ColdPredictionMismatch, "event_id=e:17"):
            raise ColdPredictionMismatch(difference)


if __name__ == "__main__":
    unittest.main()
