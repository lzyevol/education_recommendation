"""Full student-prefix A-E replay invariants on synthetic histories."""

import unittest

from experiments.phase_a_full_engine import MODES, score_student
from experiments.reset_protocol import Interaction, score_sequence
from src.knowledge.estimator import BKTParameters


PARAMS = BKTParameters(0.30, 0.05, 0.20, 0.05)


class FullEngineTests(unittest.TestCase):
    def test_A_matches_full_scorer_across_cold_prefix_and_exclusion(self):
        events = [Interaction(f"e:{i}", 7, i, (3, 4), i % 2, i + 1)
                  for i in range(205)]
        events[204] = Interaction("e:204", 7, 1, (3, 4), 0, 2)
        actual = list(score_student(events, PARAMS, modes=("A",)))
        expected = list(score_sequence(events, PARAMS, history_mode="full"))
        self.assertEqual(len(actual), len(expected))
        for row, reference in zip(actual, expected):
            self.assertEqual(row["event_id"], reference["event_id"])
            self.assertEqual(row["predictions"]["A"], reference["prediction"])
            self.assertEqual(row["kc_predictions"]["A"], reference["kc_predictions"])
            self.assertEqual(row["kc_history_counts"], reference["kc_history_counts"])

    def test_E_matches_C_count_on_student_prefix_without_future_answers(self):
        events = [Interaction(f"e:{i}", 8, i, (3,), 1 if i % 5 < 3 else 0, i + 1)
                  for i in range(202)]
        before = list(score_student(events, PARAMS, modes=MODES))
        changed_future = events + [Interaction("e:202", 8, 202, (3,), 0, 203)]
        after = list(score_student(changed_future, PARAMS, modes=MODES))
        self.assertEqual(before, after[:len(before)])
        self.assertGreater(before[200]["deferred"]["C"], 0)
        for row in before:
            self.assertEqual(row["E_selected_count"], row["deferred"]["C"])
            self.assertEqual(row["deferred"]["E"], row["deferred"]["C"])
            self.assertEqual(row["deferred"]["B"],
                             row["deferred"]["C"] + row["deferred"]["D"])


if __name__ == "__main__":
    unittest.main()
