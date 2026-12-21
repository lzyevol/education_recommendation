import unittest
from dataclasses import replace

from src.data.learner_memory import LearnerMemory
from src.data.learning_event import LearningEvent
from src.knowledge.estimator import BKTParameters


def event(
    event_id: str,
    knowledge_points: tuple[int, ...] = (10,),
    correct: int = 1,
    timestamp_ms: int = 1000,
) -> LearningEvent:
    return LearningEvent(
        event_id=event_id,
        student_id=7,
        question_id=20,
        knowledge_point_ids=knowledge_points,
        correct=correct,
        timestamp_ms=timestamp_ms,
        fold=0,
        selectmask=1,
        source_file="question_level/train_valid_sequences_quelevel.csv",
        source_row=int(event_id.rsplit(":", 1)[-1]),
        position=3,
        window_index=5,
    )


class LearnerMemoryTests(unittest.TestCase):
    def setUp(self):
        self.params = BKTParameters(0.2, 0.1, 0.2, 0.1)
        self.memory = LearnerMemory(student_id=7)

    def test_single_kc_version_trace_and_history(self):
        first = event("event:1")
        steps = self.memory.process_event(first, self.params)
        self.assertEqual(len(steps), 1)
        self.assertAlmostEqual(steps[0].predicted_correct, 0.34)
        self.assertEqual(self.memory.memory_version, 1)
        self.assertEqual(self.memory.get_state(10).observation_count, 1)
        self.assertIsNone(self.memory.state_at(0, 10))
        self.assertEqual(self.memory.state_at(1, 10), steps[0].state)
        record = self.memory.trace_evidence(first.event_id)
        self.assertEqual(record.event.source_row, 1)
        self.assertEqual(record.event.position, 3)
        self.assertEqual(record.event.window_index, 5)
        self.assertEqual(record.event.position_role, "target")
        self.assertEqual(record.steps, steps)
        self.assertEqual(len(self.memory.get_history()), 1)

    def test_multiple_kcs_are_atomic_and_one_version(self):
        first = event("event:1", (10, 11))
        steps = self.memory.process_event(first, self.params)
        self.assertEqual(len(steps), 2)
        self.assertEqual(self.memory.memory_version, 1)
        self.assertEqual(len(self.memory.get_history()), 1)
        self.assertEqual({10, 11}, set(self.memory.knowledge_states))
        self.assertTrue(all(abs(step.predicted_correct - 0.34) < 1e-12 for step in steps))
        self.assertEqual(len(self.memory.get_history()[0].next_states), 2)

        # 第二个 KC 时间逆序时，第一个 KC 即使已算出也不能局部提交。
        other = LearnerMemory(student_id=7)
        other.process_event(event("event:1", (11,), timestamp_ms=1001), self.params)
        second = event("event:2", (10, 11), timestamp_ms=1000)
        prior_states = dict(other.knowledge_states)
        with self.assertRaises(ValueError):
            other.process_event(second, self.params)
        self.assertEqual(other.knowledge_states, prior_states)
        self.assertEqual(other.memory_version, 1)
        self.assertNotIn(second.event_id, other.evidence_records)

    def test_duplicate_event_is_idempotent_and_conflicting_decision_rejected(self):
        first = event("event:1")
        initial = self.memory.process_event(first, self.params)
        repeated = self.memory.process_event(first, self.params)
        self.assertIs(repeated, initial)
        self.assertEqual(self.memory.memory_version, 1)
        self.assertEqual(self.memory.get_state(10).observation_count, 1)
        with self.assertRaises(ValueError):
            self.memory.defer_event(first, "重新解释")
        with self.assertRaises(ValueError):
            self.memory.process_event(replace(first, correct=0), self.params)

    def test_explicit_deferral_preserves_probability_and_records_reason(self):
        first = event("event:1")
        self.memory.process_event(first, self.params)
        before = self.memory.get_state(10)
        held = event("event:2", correct=0, timestamp_ms=1001)
        deferred = self.memory.defer_event(held, "证据来源需核对")
        self.assertEqual(deferred.decision, "defer")
        self.assertEqual(deferred.reason, "证据来源需核对")
        self.assertEqual(self.memory.memory_version, 2)
        self.assertEqual(self.memory.get_state(10), before)
        self.assertEqual(self.memory.state_at(2, 10), before)
        self.assertIs(self.memory.defer_event(held, "证据来源需核对"), deferred)
        self.assertEqual(self.memory.memory_version, 2)
        with self.assertRaises(ValueError):
            self.memory.process_event(held, self.params)

    def test_conflict_record_is_explicit_and_does_not_update_state(self):
        first = event("event:1", timestamp_ms=1000)
        second = event("event:2", correct=0, timestamp_ms=1001)
        self.memory.process_event(first, self.params)
        self.memory.process_event(second, self.params)
        before = self.memory.get_state(10)
        conflict = self.memory.record_conflict(10, (first.event_id, second.event_id), "相反作答需人工复核")
        self.assertEqual(conflict.recorded_at_version, 2)
        self.assertEqual(conflict.evidence_ids, (first.event_id, second.event_id))
        self.assertEqual(self.memory.get_state(10), before)
        self.assertEqual(self.memory.memory_version, 2)
        self.assertEqual(len(self.memory.conflict_records), 1)
        self.assertNotEqual(self.memory.state_at(1, 10), self.memory.state_at(2, 10))
        with self.assertRaises(ValueError):
            self.memory.record_conflict(11, (first.event_id, second.event_id), "错误知识点")


if __name__ == "__main__":
    unittest.main()
