import unittest

from src.data.kc_observation import KCObservation
from src.data.learning_event import LearningEvent
from src.knowledge.estimator import BKTParameters, BKTTracker


def make_event(correct=1, knowledge_points=(10,), timestamp=1000):
    return LearningEvent(
        event_id="example:2:3",
        student_id=7,
        question_id=9,
        knowledge_point_ids=knowledge_points,
        correct=correct,
        timestamp_ms=timestamp,
        fold=2,
        selectmask=1,
        source_file="question_level/example.csv",
        source_row=2,
        position=3,
    )


class BKTTests(unittest.TestCase):
    def test_predict_before_observe_and_update(self):
        tracker = BKTTracker(BKTParameters(0.2, 0.1, 0.2, 0.1))
        first = tracker.process_event(make_event(correct=1))[0]
        self.assertAlmostEqual(first.predicted_correct, 0.34)
        self.assertAlmostEqual(first.posterior_mastery, 0.18 / 0.34)
        self.assertAlmostEqual(first.state.mastery_probability, 0.18 / 0.34 + (1 - 0.18 / 0.34) * 0.1)
        self.assertEqual(first.state.observation_count, 1)
        self.assertEqual(first.state.last_evidence_id, "question_level/example.csv:2:3:kc:10")

        second = tracker.process_event(make_event(correct=0, timestamp=1001))[0]
        self.assertAlmostEqual(
            second.predicted_correct,
            first.state.mastery_probability * 0.9 + (1 - first.state.mastery_probability) * 0.2,
        )
        self.assertLess(second.state.mastery_probability, first.state.mastery_probability)

    def test_multiple_kcs_are_one_question_event(self):
        tracker = BKTTracker()
        steps = tracker.process_event(make_event(knowledge_points=(10, 11)))
        self.assertEqual(tracker.question_event_count, 1)
        self.assertEqual(tracker.kc_observation_count, 2)
        self.assertEqual([step.observation.is_repeat for step in steps], [0, 1])
        self.assertEqual([step.observation.knowledge_point_id for step in steps], [10, 11])
        self.assertTrue(all(step.predicted_correct == steps[0].predicted_correct for step in steps))

    def test_source_validation_and_order(self):
        observation = KCObservation.from_learning_event(make_event())[0]
        self.assertEqual((observation.fold, observation.selectmask, observation.source_row, observation.position), (2, 1, 2, 3))
        tracker = BKTTracker()
        tracker.process_event(make_event(timestamp=1001))
        with self.assertRaises(ValueError):
            tracker.process_event(make_event(timestamp=1000))
        self.assertEqual(tracker.question_event_count, 1)
        with self.assertRaises(ValueError):
            KCObservation.from_learning_event(make_event(knowledge_points=(10, 10)))


if __name__ == "__main__":
    unittest.main()
