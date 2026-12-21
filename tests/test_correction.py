"""Versioned correction gates on controlled KC evidence streams (stage 3.1)."""

import unittest
from dataclasses import replace
from math import log

from src.data.kc_observation import KCObservation
from src.data.learner_memory import LearnerMemory
from src.data.learning_event import LearningEvent
from src.evidence.evaluator import EvidenceDecision
from src.knowledge.estimator import BKTParameters, update
from src.memory.trace import (
    EvidenceDetector, calibrate_surprise, locate_evidence,
    surprise_percentile, trace_correction_chain, trace_evidence_chain,
)
from src.memory.updater import EvidenceCorrection, PhysicalEvidence, correct_evidence


PARAMS = BKTParameters(0.30, 0.05, 0.20, 0.10)


def event(row, correct, *, kcs=(10,), timestamp=None, question=None):
    return LearningEvent(
        event_id=f"event:{row}", student_id=7,
        question_id=row if question is None else question,
        knowledge_point_ids=kcs, correct=correct,
        timestamp_ms=1000 + row if timestamp is None else timestamp,
        fold=0, selectmask=1, source_file="controlled.csv", source_row=row,
        position=0,
    )


def evidence_id(source, kc=10):
    return next(observation.evidence_id for observation in
                KCObservation.from_learning_event(source)
                if observation.knowledge_point_id == kc)


def replay(items):
    """Build an independent clean memory with a sealed, explicit weight stream."""
    memory = LearnerMemory(7)
    for source, weights in items:
        if weights is None:
            memory.process_event(source, PARAMS)
        elif weights == "defer":
            memory.defer_event(source, "sealed deferral")
        else:
            decisions = tuple(EvidenceDecision(
                source.event_id, kc, weight, "ordinary", "sealed weight", 0, None)
                for kc, weight in zip(source.knowledge_point_ids, weights, strict=True))
            memory.process_decisions(source, PARAMS, decisions)
    return memory


class CorrectionTests(unittest.TestCase):
    def assert_state_matches(self, actual, expected):
        self.assertIsNotNone(actual)
        self.assertIsNotNone(expected)
        self.assertLessEqual(abs(actual.mastery_probability - expected.mastery_probability), 1e-12)
        self.assertEqual(actual.student_id, expected.student_id)
        self.assertEqual(actual.knowledge_point_id, expected.knowledge_point_id)
        self.assertEqual(actual.observation_count, expected.observation_count)
        self.assertEqual(actual.last_updated_ms, expected.last_updated_ms)
        self.assertEqual(actual.last_evidence_id, expected.last_evidence_id)

    def old_states(self, memory, kcs=(10, 11, 12)):
        return {(version, kc): memory.state_at(version, kc)
                for version in range(memory.memory_version + 1) for kc in kcs}

    def assert_old_states_unchanged(self, memory, snapshot):
        for (version, kc), original in snapshot.items():
            self.assertEqual(memory.state_at(version, kc), original)

    def test_answer_correction_matches_clean_replay_and_preserves_trace(self):
        first, wrong, last = event(1, 1), event(2, 0), event(3, 1)
        dirty = replay(((first, (1,)), (wrong, (1,)), (last, (1,))))
        clean = replay(((first, (1,)), (replace(wrong, correct=1), (1,)), (last, (1,))))
        old = self.old_states(dirty)
        original_record = dirty.trace_evidence(wrong.event_id)
        correction = correct_evidence(
            dirty, evidence_id(wrong), EvidenceCorrection("answer", 1, "known injected flip"), PARAMS)

        self.assertEqual(correction.decision, "correct")
        self.assertEqual(correction.version, 4)
        self.assertNotEqual(correction.event.event_id, wrong.event_id)
        self.assertIs(dirty.trace_evidence(wrong.event_id), original_record)
        self.assertEqual(correction.target_evidence_id, evidence_id(wrong))
        self.assertEqual([entry.event_id for entry in correction.replay],
                         [wrong.event_id, last.event_id])
        self.assert_state_matches(dirty.get_state(10), clean.get_state(10))
        self.assert_state_matches(dirty.state_at(correction.version, 10), clean.get_state(10))
        self.assert_old_states_unchanged(dirty, old)
        location, chain = trace_evidence_chain(dirty, evidence_id(wrong))
        self.assertIs(location.record, original_record)
        self.assertEqual(location.weight, 1)
        self.assertEqual(chain, (correction,))

    def test_duplicate_correction_skips_only_second_physical_observation(self):
        first = event(1, 1, question=30, timestamp=1000)
        duplicate = event(2, 1, question=30, timestamp=1000)
        last = event(3, 0, question=31, timestamp=1001)
        dirty = replay(((first, (1,)), (duplicate, (1,)), (last, (1,))))
        clean = replay(((first, (1,)), (last, (1,))))
        old = self.old_states(dirty)
        correction = correct_evidence(
            dirty, evidence_id(duplicate),
            EvidenceCorrection("duplicate", reason="second physical copy"), PARAMS)

        self.assertEqual(dirty.memory_version, 4)
        self.assertIsNone(correction.replay[0].effective_observation)
        self.assertEqual(correction.replay[0].prior_state, correction.replay[0].next_state)
        self.assert_state_matches(dirty.get_state(10), clean.get_state(10))
        self.assert_old_states_unchanged(dirty, old)

    def test_timestamp_correction_restores_monotonic_source_order(self):
        other_kc = event(1, 1, kcs=(11,), timestamp=1100)
        wrong_time = event(2, 0, kcs=(10,), timestamp=1000)
        later = event(3, 1, kcs=(10,), timestamp=1200)
        dirty = replay(((other_kc, (1,)), (wrong_time, (1,)), (later, (1,))))
        clean = replay(((other_kc, (1,)),
                        (replace(wrong_time, timestamp_ms=1150), (1,)),
                        (later, (1,))))
        old = self.old_states(dirty)
        other_before = dirty.get_state(11)
        correction = correct_evidence(
            dirty, evidence_id(wrong_time),
            EvidenceCorrection("timestamp", 1150, "injected student order error"), PARAMS)

        self.assertEqual(correction.replay[0].effective_observation.timestamp_ms, 1150)
        self.assert_state_matches(dirty.get_state(10), clean.get_state(10))
        self.assertEqual(dirty.get_state(11), other_before)
        self.assert_old_states_unchanged(dirty, old)

    def test_false_alias_restoration_uses_sealed_physical_weight_and_anchor(self):
        first, omitted, last = event(1, 1), event(2, 0), event(3, 1)
        dirty = replay(((first, (1,)), (last, (1,))))
        clean = replay(((first, (1,)), (omitted, (1,)), (last, (1,))))
        old = self.old_states(dirty)
        missing_id = evidence_id(omitted)
        source = PhysicalEvidence(omitted, 10, 1, first.event_id)
        with self.assertRaises(KeyError):
            locate_evidence(dirty, missing_id)
        correction = correct_evidence(
            dirty, missing_id, EvidenceCorrection("alias", reason="false boundary fold"),
            PARAMS, physical_ledger={missing_id: source})

        self.assertEqual(correction.version, 3)
        self.assertEqual(correction.replay[0].event_id, omitted.event_id)
        self.assertIsNone(correction.replay[0].source_version)
        self.assertEqual(correction.replay[0].recorded_weight, 1)
        self.assertEqual(trace_correction_chain(dirty, missing_id), (correction,))
        self.assertEqual(trace_evidence_chain(dirty, missing_id), (None, (correction,)))
        self.assert_state_matches(dirty.get_state(10), clean.get_state(10))
        self.assert_state_matches(dirty.state_at(correction.version, 10), clean.get_state(10))
        self.assert_old_states_unchanged(dirty, old)

    def test_replay_keeps_recorded_zero_weight_after_answer_change(self):
        wrong, deferred, last = event(1, 0), event(2, 0), event(3, 1)
        dirty = replay(((wrong, (1,)), (deferred, (0,)), (last, (1,))))
        clean = replay(((replace(wrong, correct=1), (1,)),
                        (deferred, (0,)), (last, (1,))))
        correction = correct_evidence(
            dirty, evidence_id(wrong), EvidenceCorrection("answer", 1, "flip"), PARAMS)

        self.assertEqual(locate_evidence(dirty, evidence_id(deferred)).weight, 0)
        held = next(entry for entry in correction.replay if entry.event_id == deferred.event_id)
        self.assertEqual(held.recorded_weight, 0)
        self.assertEqual(held.prior_state, held.next_state)
        self.assert_state_matches(dirty.get_state(10), clean.get_state(10))

    def test_legacy_apply_and_defer_weights_are_replayed_without_rule(self):
        wrong, deferred, last = event(1, 0), event(2, 1), event(3, 1)
        dirty = replay(((wrong, None), (deferred, "defer"), (last, None)))
        clean = replay(((replace(wrong, correct=1), None),
                        (deferred, "defer"), (last, None)))
        correction = correct_evidence(
            dirty, evidence_id(wrong), EvidenceCorrection("answer", 1, "flip"), PARAMS)

        self.assertEqual(locate_evidence(dirty, evidence_id(wrong)).weight, 1)
        self.assertEqual(locate_evidence(dirty, evidence_id(deferred)).weight, 0)
        self.assertEqual([entry.recorded_weight for entry in correction.replay], [1, 0, 1])
        self.assert_state_matches(dirty.get_state(10), clean.get_state(10))

    def test_multikc_correction_is_one_version_and_does_not_change_other_kc(self):
        wrong = event(1, 0, kcs=(10, 11))
        later = event(2, 1, kcs=(10, 11))
        dirty = replay(((wrong, (1, 1)), (later, (1, 1))))
        old = self.old_states(dirty)
        other_before = dirty.get_state(11)
        initial = dirty.state_at(0, 10)
        self.assertIsNone(initial)
        corrected_first = replace(KCObservation.from_learning_event(wrong)[0], correct=1)
        state = update(corrected_first,
                       dirty.get_history()[0].kc_decisions[0].prior_state, PARAMS).state
        state = update(KCObservation.from_learning_event(later)[0], state, PARAMS).state
        correction = correct_evidence(
            dirty, evidence_id(wrong), EvidenceCorrection("answer", 1, "one KC only"), PARAMS)

        self.assertEqual(dirty.memory_version, 3)
        self.assertEqual(len(dirty.get_history()), 3)
        self.assertEqual(len(correction.next_states), 1)
        self.assertEqual(correction.next_states[0].knowledge_point_id, 10)
        self.assertEqual(dirty.get_state(11), other_before)
        self.assert_state_matches(dirty.get_state(10), state)
        self.assert_old_states_unchanged(dirty, old)

    def test_same_content_five_retries_are_idempotent_even_if_reason_changes(self):
        wrong, last = event(1, 0), event(2, 1)
        memory = replay(((wrong, (1,)), (last, (1,))))
        evidence = evidence_id(wrong)
        first = correct_evidence(
            memory, evidence, EvidenceCorrection("answer", 1, "first rationale"), PARAMS)
        version = memory.memory_version
        history = memory.get_history()
        states = dict(memory.knowledge_states)
        for attempt in range(5):
            repeated = correct_evidence(
                memory, evidence,
                EvidenceCorrection("answer", 1, f"repeated rationale {attempt}"), PARAMS)
            self.assertIs(repeated, first)
            self.assertEqual(memory.memory_version, version)
            self.assertEqual(memory.get_history(), history)
            self.assertEqual(memory.knowledge_states, states)

    def test_invalid_or_conflicting_correction_never_partially_commits(self):
        first, later = event(1, 1, kcs=(10, 11), timestamp=1000), event(2, 0, kcs=(10, 11), timestamp=1010)
        memory = replay(((first, (1, 1)), (later, (1, 1))))
        before = (memory.memory_version, memory.get_history(),
                  dict(memory.knowledge_states), dict(memory.evidence_records),
                  memory.last_updated_ms)
        with self.assertRaises(ValueError):
            correct_evidence(memory, evidence_id(first),
                             EvidenceCorrection("timestamp", 1020, "invalid order"), PARAMS)
        with self.assertRaises(KeyError):
            correct_evidence(memory, "missing:kc:10",
                             EvidenceCorrection("answer", 0, "missing source"), PARAMS)
        with self.assertRaises(KeyError):
            correct_evidence(memory, "missing:kc:10",
                             EvidenceCorrection("alias", reason="missing ledger"), PARAMS)
        self.assertEqual((memory.memory_version, memory.get_history(),
                          dict(memory.knowledge_states), dict(memory.evidence_records),
                          memory.last_updated_ms), before)

        correct_evidence(memory, evidence_id(first),
                         EvidenceCorrection("answer", 0, "first change"), PARAMS)
        after_first = (memory.memory_version, memory.get_history(), dict(memory.knowledge_states))
        with self.assertRaises(ValueError):
            correct_evidence(memory, evidence_id(first),
                             EvidenceCorrection("duplicate", reason="different change"), PARAMS)
        self.assertEqual((memory.memory_version, memory.get_history(),
                          dict(memory.knowledge_states)), after_first)

    def test_different_evidence_same_kc_sequential_corrections_compose(self):
        first, second, last = event(1, 0), event(2, 0), event(3, 1)
        dirty = replay(((first, (1,)), (second, (1,)), (last, (1,))))
        clean = replay(((replace(first, correct=1), (1,)),
                        (replace(second, correct=1), (1,)), (last, (1,))))
        old = self.old_states(dirty)
        first_fix = correct_evidence(
            dirty, evidence_id(first), EvidenceCorrection("answer", 1, "first flip"), PARAMS)
        first_fix_state = dirty.state_at(first_fix.version, 10)
        second_fix = correct_evidence(
            dirty, evidence_id(second), EvidenceCorrection("answer", 1, "second flip"), PARAMS)

        self.assertEqual(second_fix.version, first_fix.version + 1)
        self.assertEqual(dirty.state_at(first_fix.version, 10), first_fix_state)
        self.assertEqual(trace_correction_chain(dirty, evidence_id(first)), (first_fix,))
        self.assertEqual(trace_correction_chain(dirty, evidence_id(second)), (second_fix,))
        self.assert_state_matches(dirty.get_state(10), clean.get_state(10))
        self.assert_old_states_unchanged(dirty, old)


class DetectorTests(unittest.TestCase):
    def test_distinct_physical_observations_with_same_logical_key_are_duplicate(self):
        detector = EvidenceDetector(7)
        first = event(1, 1, question=40, timestamp=1000)
        second = event(2, 1, question=40, timestamp=1000)
        changed_key = event(3, 1, question=41, timestamp=1000)
        self.assertEqual(detector.observe(first).structural_flags, ())
        duplicate = detector.observe(second)
        self.assertEqual(duplicate.structural_flags, ("duplicate",))
        self.assertNotEqual(evidence_id(first), evidence_id(second))
        novel = detector.observe(changed_key)
        self.assertEqual(novel.structural_flags, ())
        self.assertEqual(novel.scores[0].prior_count, 1)

    def test_valid_boundary_alias_is_not_duplicate_or_history_and_false_fold_is_flagged(self):
        prefix = [event(row, 1, timestamp=900 + row) for row in range(1, 5)]
        left = replace(event(5, 1, question=70, timestamp=1000),
                       window_index=5, position=199)
        alias = replace(event(6, 1, question=70, timestamp=1000),
                        window_index=6, position=0)
        next_event = event(7, 0, question=71, timestamp=1001)
        detector = EvidenceDetector(7)
        for prior in prefix:
            detector.observe(prior)
        detector.observe(left)
        folded = detector.observe(alias, alias_of=left.event_id)
        self.assertTrue(folded.valid_alias)
        self.assertEqual(folded.structural_flags, ())
        self.assertEqual(folded.scores, ())
        self.assertEqual(detector.observe(next_event).scores[0].prior_count, 5)

        wrong_alias = replace(alias, question_id=72)
        bad = EvidenceDetector(7)
        bad.observe(left)
        flagged = bad.observe(wrong_alias, alias_of=left.event_id)
        self.assertFalse(flagged.valid_alias)
        self.assertEqual(flagged.structural_flags, ("alias_misfold",))
        self.assertEqual(flagged.scores, ())

    def test_timestamp_detects_student_order_not_only_same_kc(self):
        detector = EvidenceDetector(7)
        first = event(1, 1, kcs=(11,), timestamp=2000)
        backwards = event(2, 0, kcs=(10,), timestamp=1999)
        equal_time = event(3, 1, kcs=(12,), timestamp=2000)
        self.assertEqual(detector.observe(first).structural_flags, ())
        self.assertEqual(detector.observe(backwards).structural_flags,
                         ("timestamp_nonmonotonic",))
        self.assertEqual(detector.observe(equal_time).structural_flags, ())

    def test_answer_surprise_uses_five_previous_answers_and_no_future(self):
        prefix = [event(row, 1) for row in range(1, 6)]
        sixth = event(6, 0)
        detector = EvidenceDetector(7, answer_threshold=1.0)
        audits = [detector.observe(source) for source in (*prefix, sixth)]
        self.assertTrue(all(audit.scores[0].surprise is None for audit in audits[:5]))
        score = audits[5].scores[0]
        self.assertEqual(score.prior_count, 5)
        self.assertAlmostEqual(score.prior_correct_probability, 6 / 7)
        self.assertAlmostEqual(score.surprise, log(7))
        self.assertTrue(score.answer_alert)

        before = EvidenceDetector(7, answer_threshold=1.0)
        after = EvidenceDetector(7, answer_threshold=1.0)
        first_path = [before.observe(source) for source in (*prefix, sixth, event(7, 1))]
        second_path = [after.observe(source) for source in (*prefix, sixth, event(7, 0))]
        self.assertEqual(first_path[:6], second_path[:6])

    def test_structure_flags_remain_separate_from_answer_alarm(self):
        detector = EvidenceDetector(7, answer_threshold=0.0)
        for row in range(1, 6):
            detector.observe(event(row, 1))
        source = event(6, 0, question=60, timestamp=1006)
        duplicate = event(7, 0, question=60, timestamp=1006)
        detector.observe(source)
        flagged = detector.observe(duplicate)
        self.assertIn("duplicate", flagged.structural_flags)
        self.assertTrue(flagged.scores[0].answer_alert)
        self.assertFalse(len(duplicate.knowledge_point_ids) == 1 and
                         flagged.scores[0].prior_count >= 5 and
                         not flagged.structural_flags)

    def test_nearest_rank_calibration_and_threshold_ties(self):
        distinct = calibrate_surprise(range(100))
        self.assertEqual(distinct.threshold, 98)
        self.assertEqual(distinct.observation_count, 100)
        self.assertEqual(distinct.alert_count, 1)
        self.assertAlmostEqual(distinct.empirical_alert_rate, 0.01)
        tied = calibrate_surprise([0.0] * 98 + [1.0, 1.0])
        self.assertEqual(tied.threshold, 1.0)
        self.assertEqual(tied.alert_count, 0)
        self.assertEqual(tied.empirical_alert_rate, 0.0)
        self.assertAlmostEqual(surprise_percentile(0.0, [0.0, 0.0, 1.0, 2.0]), 0.5)


if __name__ == "__main__":
    unittest.main()
