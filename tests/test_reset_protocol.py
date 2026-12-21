"""Protocol invariants that are independent of the frozen test regression."""

import csv
import tempfile
import unittest
from pathlib import Path

from experiments.reset_protocol import Interaction, Window, evaluate, load_windows, score_sequence
from src.data.learning_event import LearningEvent
from src.knowledge.estimator import BKTParameters


PARAMS = BKTParameters(0.30, 0.05, 0.20, 0.05)


def event(row, position, question, answer, mask, timestamp=100):
    return LearningEvent(
        event_id=f"synthetic:{row}:{position}", student_id=7,
        question_id=question, knowledge_point_ids=(3,), correct=answer,
        timestamp_ms=timestamp, fold=0, selectmask=mask,
        source_file="synthetic.csv", source_row=row, position=position,
    )


class ResetProtocolTests(unittest.TestCase):
    def test_same_target_history_is_excluded_and_targets_do_not_update(self):
        # Matching target history is skipped even though its answer differs.
        # The valid history at position 1 then updates the state once.
        first = Window(0, 7, 0, (
            event(0, 0, 10, 0, -1),
            event(0, 1, 11, 1, 0, 101),
            event(0, 2, 10, 1, 1),
            event(0, 3, 12, 0, 1, 102),
        ))
        second = Window(1, 7, 0, (event(1, 0, 13, 1, 1),))
        actual = list(evaluate([first, second], PARAMS))
        self.assertEqual(len(actual), 3)
        self.assertAlmostEqual(actual[0]["prediction"], actual[1]["prediction"])
        self.assertAlmostEqual(actual[2]["prediction"], 0.425)
        self.assertGreater(actual[0]["prediction"], 0.425)

    def test_student_fold_filter_and_physical_row_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.csv"
            with path.open("w", encoding="utf-8", newline="") as destination:
                writer = csv.writer(destination)
                writer.writerow(("fold", "uid", "questions", "concepts", "responses",
                                 "timestamps", "selectmasks"))
                writer.writerow((0, 7, "10", "3", "1", "100", "1"))
                writer.writerow((1, 8, "10", "3", "0", "100", "1"))
                writer.writerow((0, 7, "11", "3", "1", "101", "1"))
            windows = list(load_windows(path, student_ids={7}, folds={0}, max_rows=2))
            self.assertEqual([window.source_row for window in windows], [0])
            self.assertEqual(len(list(evaluate(windows, PARAMS))), 1)

    def test_sliding_single_kc_cold_prefix(self):
        events = [Interaction(f"e:{i}", 7, i, (3,), i % 2, 100 + i)
                  for i in range(201)]
        scores = list(score_sequence(events, PARAMS, history_mode="capped"))
        self.assertTrue(all(row["prediction"] == scores[0]["prediction"]
                            and row["min_history"] == 0 for row in scores[:200]))
        self.assertEqual(scores[200]["min_history"], 199)

    def test_sliding_multi_kc_prediction_precedes_update(self):
        events = [Interaction(f"e:{i}", 7, i, (3, 4), 1, 100 + i)
                  for i in range(200)]
        events.append(Interaction("e:200", 7, 200, (3, 4), 0, 300))
        scores = list(score_sequence(events, PARAMS, history_mode="capped"))
        self.assertEqual(scores[200]["kc_predictions"][0], scores[200]["kc_predictions"][1])
        self.assertEqual(scores[200]["prediction"], scores[200]["kc_predictions"][0])

    def test_sliding_199_boundary_and_same_key_exclusion(self):
        events = [Interaction(f"e:{i}", 7, i, (9,), 1, 100 + i)
                  for i in range(201)]
        events[0] = Interaction("e:0", 7, 999, (3,), 0, 100)
        events[1] = Interaction("e:1", 7, 998, (3,), 1, 101)
        events[199] = Interaction("e:199", 7, 997, (3,), 1, 299)
        events[200] = Interaction("e:200", 7, 998, (3,), 0, 101)
        capped = list(score_sequence(events, PARAMS, history_mode="capped"))
        full = list(score_sequence(events, PARAMS, history_mode="full"))
        self.assertEqual(capped[200]["min_history"], 1)  # index 0 expired; index 1 excluded
        self.assertEqual(full[200]["min_history"], 2)  # index 0 remains; index 1 excluded
        self.assertNotEqual(capped[200]["prediction"], full[200]["prediction"])


if __name__ == "__main__":
    unittest.main()
