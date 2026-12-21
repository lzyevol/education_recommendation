"""Event-level correction gates, using only controlled in-memory evidence."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from src.data.kc_observation import KCObservation
from src.data.learner_memory import LearnerMemory
from src.data.learning_event import LearningEvent
from src.evidence.evaluator import EvidenceDecision
from src.knowledge.estimator import BKTParameters, update
from src.memory.trace import trace_correction_chain, trace_evidence_chain
from src.memory.updater import (
    EvidenceCorrection, EventCorrectionUpdate, PhysicalEvidence, correct_event, correct_evidence,
)


PARAMS = BKTParameters(0.5, 0.05, 0.20, 0.15)


def event(position, answer, kcs=(10, 11)):
    return LearningEvent(
        f"controlled:{position}", 7, position, kcs, answer, 1000 + position,
        0, 1, "controlled.csv", 0, position)


def build(events, weights=None):
    memory = LearnerMemory(7)
    for current in events:
        if weights is None or current.event_id not in weights:
            memory.process_event(current, PARAMS)
        else:
            decisions = tuple(EvidenceDecision(
                current.event_id, kc, weight, "ordinary", "sealed weight", 0, None)
                for kc, weight in zip(current.knowledge_point_ids,
                                      weights[current.event_id], strict=True))
            memory.process_decisions(current, PARAMS, decisions)
    return memory


def snapshot(memory):
    return (memory.memory_version, memory.get_history(),
            dict(memory.knowledge_states), dict(memory.evidence_records),
            tuple(memory.conflict_records), memory.last_updated_ms)


def ledger_for(source, predecessor, weights):
    records = [PhysicalEvidence(source, kc, weight, predecessor)
               for kc, weight in zip(source.knowledge_point_ids, weights, strict=True)]
    return {item.observation.evidence_id: item for item in records}


class EventCorrectionTests(unittest.TestCase):
    def assert_same_state(self, actual, expected):
        self.assertLessEqual(abs(actual.mastery_probability -
                                 expected.mastery_probability), 1e-12)
        self.assertEqual(actual.observation_count, expected.observation_count)
        self.assertEqual(actual.last_evidence_id, expected.last_evidence_id)
        self.assertEqual(actual.last_updated_ms, expected.last_updated_ms)

    def test_modify_all_kcs_commits_once_and_preserves_old_versions(self):
        sources = (event(0, 1), event(1, 0), event(2, 1), event(3, 0, (12,)))
        memory = build(sources)
        clean = build((sources[0], replace(sources[1], correct=1), *sources[2:]))
        old = {(version, kc): memory.state_at(version, kc)
               for version in range(5) for kc in (10, 11, 12)}
        original = memory.trace_evidence(sources[1].event_id)
        other = memory.get_state(12)
        with patch("src.memory.updater.correct_evidence", wraps=correct_evidence) as primitive:
            result = correct_event(memory, sources[1].event_id,
                                   EvidenceCorrection("answer", 1, "controlled flip"), PARAMS)
        self.assertEqual(primitive.call_count, 2)
        self.assertIsInstance(result, EventCorrectionUpdate)
        self.assertEqual(memory.memory_version, 5)
        self.assertEqual(len(memory.get_history()), 5)
        self.assertEqual(len(memory.evidence_records), 5)
        self.assertIs(memory.trace_evidence(sources[1].event_id), original)
        self.assertEqual(memory.get_state(12), other)
        self.assertEqual(set(result.replay_chains), {10, 11})
        for kc in (10, 11):
            self.assert_same_state(memory.get_state(kc), clean.get_state(kc))
            self.assert_same_state(memory.state_at(5, kc), clean.get_state(kc))
        for key, value in old.items():
            self.assertEqual(memory.state_at(*key), value)
        for child in result.kc_corrections:
            self.assertEqual(child.version, 5)
            self.assertEqual(child.event.event_id, result.event.event_id)
            self.assertEqual(child.replay[0].event_id, sources[1].event_id)
            self.assertEqual(child.replay[0].effective_observation.correct, 1)
            original_location, chain = trace_evidence_chain(memory, child.target_evidence_id)
            self.assertIs(original_location.record, original)
            self.assertEqual(chain, (child,))

    def test_revoke_removes_all_kc_observations_and_preserves_source(self):
        sources = (event(0, 1), event(1, 0), event(2, 1))
        memory = build(sources)
        clean = build((sources[0], sources[2]))
        result = correct_event(memory, sources[1].event_id,
                               EvidenceCorrection("duplicate", reason="controlled revoke"), PARAMS)
        self.assertEqual(memory.memory_version, 4)
        self.assertEqual(result.target_event_id, sources[1].event_id)
        self.assertEqual(len(result.target_evidence_ids), 2)
        self.assertEqual(memory.trace_evidence(sources[1].event_id).event, sources[1])
        for child in result.kc_corrections:
            self.assertIsNone(child.replay[0].effective_observation)
            kc = child.target_knowledge_point_id
            self.assert_same_state(memory.get_state(kc), clean.get_state(kc))

    def test_one_kc_uses_same_event_entry_and_underlying_primitive(self):
        source = event(0, 0, (10,))
        memory = build((source,))
        with patch("src.memory.updater.correct_evidence", wraps=correct_evidence) as primitive:
            result = correct_event(memory, source.event_id,
                                   EvidenceCorrection("answer", 1, "flip"), PARAMS)
        self.assertEqual(primitive.call_count, 1)
        self.assertEqual(len(result.kc_corrections), 1)
        self.assertEqual(memory.memory_version, 2)
        self.assert_same_state(memory.get_state(10), build((replace(source, correct=1),)).get_state(10))

    def test_five_retries_are_idempotent_even_with_different_reason(self):
        source = event(0, 0)
        memory = build((source,))
        result = correct_event(memory, source.event_id,
                               EvidenceCorrection("answer", 1, "first"), PARAMS)
        before = snapshot(memory)
        for attempt in range(5):
            self.assertIs(correct_event(memory, source.event_id,
                                        EvidenceCorrection("answer", 1, str(attempt)), PARAMS), result)
            self.assertEqual(snapshot(memory), before)

    def test_second_kc_failure_leaves_every_original_container_unchanged(self):
        sources = (event(0, 0), event(1, 1))
        memory = build(sources)
        before = snapshot(memory)

        def fail_second(observation, prior, params):
            if observation.knowledge_point_id == 11:
                raise ValueError("controlled second-KC failure")
            return update(observation, prior, params)

        with patch("src.memory.updater.update", side_effect=fail_second):
            with self.assertRaisesRegex(ValueError, "second-KC failure"):
                correct_event(memory, sources[0].event_id,
                              EvidenceCorrection("answer", 1, "flip"), PARAMS)
        self.assertEqual(snapshot(memory), before)

    def test_existing_per_kc_correction_cannot_partially_revoke_event(self):
        source = event(0, 0)
        memory = build((source,))
        target = KCObservation.from_learning_event(source)[1].evidence_id
        correct_evidence(memory, target, EvidenceCorrection("answer", 1, "single KC"), PARAMS)
        before = snapshot(memory)
        with self.assertRaisesRegex(ValueError, "already has"):
            correct_event(memory, source.event_id,
                          EvidenceCorrection("duplicate", reason="revoke"), PARAMS)
        self.assertEqual(snapshot(memory), before)

    def test_old_primitive_composes_after_event_correction_and_retries_child(self):
        sources = (event(0, 0), event(1, 0), event(2, 1))
        memory = build(sources)
        first = correct_event(memory, sources[0].event_id,
                              EvidenceCorrection("answer", 1, "event flip"), PARAMS)
        child = first.kc_corrections[0]
        self.assertIs(correct_evidence(memory, child.target_evidence_id,
                                       EvidenceCorrection("answer", 1, "retry"), PARAMS), child)
        target = KCObservation.from_learning_event(sources[1])[0]
        second = correct_evidence(memory, target.evidence_id,
                                  EvidenceCorrection("answer", 1, "next single KC"), PARAMS)
        clean = build((replace(sources[0], correct=1), replace(sources[1], correct=1), sources[2]))
        self.assert_same_state(memory.get_state(10), clean.get_state(10))
        clean_other = build((replace(sources[0], correct=1), *sources[1:]))
        self.assert_same_state(memory.get_state(11), clean_other.get_state(11))
        self.assertEqual(second.version, first.version + 1)
        self.assertEqual(trace_correction_chain(memory, child.target_evidence_id), (child,))
        self.assertEqual(trace_correction_chain(memory, target.evidence_id), (second,))

    def test_event_corrections_compose_with_previous_single_kc_correction(self):
        sources = (event(0, 0, (10,)), event(1, 0), event(2, 1))
        memory = build(sources)
        target = KCObservation.from_learning_event(sources[0])[0]
        correct_evidence(memory, target.evidence_id,
                         EvidenceCorrection("answer", 1, "single flip"), PARAMS)
        first = correct_event(memory, sources[1].event_id,
                              EvidenceCorrection("answer", 1, "event flip"), PARAMS)
        second = correct_event(memory, sources[2].event_id,
                               EvidenceCorrection("duplicate", reason="event revoke"), PARAMS)
        clean = build((replace(sources[0], correct=1), replace(sources[1], correct=1)))
        self.assertEqual(second.version, first.version + 1)
        for kc in (10, 11):
            self.assert_same_state(memory.get_state(kc), clean.get_state(kc))

    def test_mixed_recorded_weights_survive_whole_event_modification(self):
        sources = (event(0, 1), event(1, 0), event(2, 0))
        weights = {sources[1].event_id: (0, 1), sources[2].event_id: (1, 0)}
        memory = build(sources, weights)
        clean = build((sources[0], replace(sources[1], correct=1), sources[2]), weights)
        result = correct_event(memory, sources[1].event_id,
                               EvidenceCorrection("answer", 1, "mixed flip"), PARAMS)
        self.assertEqual([child.replay[0].recorded_weight for child in result.kc_corrections], [0, 1])
        for kc in (10, 11):
            self.assert_same_state(memory.get_state(kc), clean.get_state(kc))

    def test_revoke_only_event_leaves_all_kcs_at_prior(self):
        source = event(0, 1)
        memory = build((source,))
        correct_event(memory, source.event_id,
                      EvidenceCorrection("duplicate", reason="only event"), PARAMS)
        for kc in (10, 11):
            state = memory.get_state(kc)
            self.assertEqual(state.mastery_probability, PARAMS.initial_mastery)
            self.assertEqual(state.observation_count, 0)
            self.assertIsNone(state.last_evidence_id)
            self.assertIsNone(memory.state_at(0, kc))

    def test_timestamp_correction_checks_every_kc_before_commit(self):
        first, target, later = event(0, 1), event(1, 0), event(3, 1, (11,))
        memory = build((first, target, later))
        before = snapshot(memory)
        # The new time would be valid for KC 10 but exceeds KC 11's next time.
        with self.assertRaises(ValueError):
            correct_event(memory, target.event_id,
                          EvidenceCorrection("timestamp", 1004, "late"), PARAMS)
        self.assertEqual(snapshot(memory), before)
        change = EvidenceCorrection("timestamp", 1002, "correct time")
        record = correct_event(memory, target.event_id, change, PARAMS)
        clean = build((first, replace(target, timestamp_ms=1002), later))
        self.assertEqual(record.version, 4)
        self.assertIs(correct_event(memory, target.event_id, change, PARAMS), record)
        for kc, replay in record.replay_chains.items():
            self.assertEqual(replay[0].effective_observation.timestamp_ms, 1002)
            self.assert_same_state(memory.get_state(kc), clean.get_state(kc))

    def test_alias_restores_sealed_mixed_weights_as_one_version_and_composes(self):
        first, missing, last = event(0, 0), event(1, 1), event(2, 0)
        memory = build((first, last))
        old = dict(memory.knowledge_states)
        ledger = ledger_for(missing, first.event_id, (0, 1))
        change = EvidenceCorrection("alias", reason="false fold")
        record = correct_event(memory, missing.event_id, change, PARAMS, physical_ledger=ledger)
        self.assertEqual(record.version, 3)
        self.assertEqual(record.target_evidence_ids, tuple(ledger))
        clean = build((first, missing, last), {missing.event_id: (0, 1)})
        for evidence_id, source in ledger.items():
            kc = source.knowledge_point_id
            original, (child,) = trace_evidence_chain(memory, evidence_id)
            self.assertIsNone(original)
            self.assertEqual(child.version, 3)
            self.assertEqual(child.source_evidence, source)
            self.assertEqual([entry.event_id for entry in child.replay], [missing.event_id, last.event_id])
            self.assertEqual(child.replay[0].recorded_weight, source.recorded_weight)
            self.assertEqual(memory.state_at(2, kc), old[kc])
            self.assert_same_state(memory.get_state(kc), clean.get_state(kc))
            self.assertIs(correct_evidence(memory, evidence_id, change, PARAMS,
                                           physical_ledger=ledger), child)
        before = snapshot(memory)
        reversed_ledger = dict(reversed(list(ledger.items())))
        for i in range(5):
            self.assertIs(correct_event(memory, missing.event_id, replace(change, reason=str(i)),
                                        PARAMS, physical_ledger=reversed_ledger), record)
        with self.assertRaises(ValueError):
            correct_event(memory, missing.event_id, change, PARAMS,
                          physical_ledger=ledger_for(missing, first.event_id, (1, 1)))
        self.assertEqual(snapshot(memory), before)
        correct_event(memory, first.event_id, EvidenceCorrection("answer", 1, "flip"), PARAMS)
        clean = build((replace(first, correct=1), missing, last), {missing.event_id: (0, 1)})
        for kc in (10, 11):
            self.assert_same_state(memory.get_state(kc), clean.get_state(kc))

    def test_alias_rejects_partial_disagreement_or_invalid_anchor_without_publication(self):
        first, missing, last = event(0, 0), event(1, 1), event(2, 0)
        memory = build((first, last))
        before = snapshot(memory)
        ledger = ledger_for(missing, first.event_id, (1, 1))
        a, b = ledger
        change = EvidenceCorrection("alias", reason="false fold")
        for invalid, error in (
                (None, KeyError),
                ({a: ledger[a]}, KeyError),
                ({a: ledger[b], b: ledger[a]}, ValueError),
                ({a: ledger[a], b: replace(ledger[b], after_event_id=None)}, ValueError),
                ({a: ledger[a], b: replace(ledger[b], event=replace(missing, correct=0))}, ValueError),
                (ledger_for(missing, "unknown", (1, 1)), ValueError),
                (ledger_for(replace(missing, student_id=8), first.event_id, (1, 1)), ValueError)):
            with self.subTest(ledger=invalid), self.assertRaises(error):
                correct_event(memory, missing.event_id, change, PARAMS, physical_ledger=invalid)
            self.assertEqual(snapshot(memory), before)

    def test_alias_cannot_complete_a_previously_restored_single_kc(self):
        first, missing, last = event(0, 0), event(1, 1), event(2, 0)
        memory = build((first, last))
        ledger = ledger_for(missing, first.event_id, (1, 1))
        change = EvidenceCorrection("alias", reason="false fold")
        correct_evidence(memory, next(iter(ledger)), change, PARAMS, physical_ledger=ledger)
        before = snapshot(memory)
        for source in (missing, replace(missing, source_row=99)):
            with self.assertRaisesRegex(ValueError, "already has"):
                correct_event(memory, missing.event_id, change, PARAMS,
                              physical_ledger=ledger_for(source, first.event_id, (1, 1)))
            self.assertEqual(snapshot(memory), before)

    def test_event_replay_preserves_legacy_deferred_suffix(self):
        first, deferred, last = event(0, 0), event(1, 1), event(2, 0)
        memory = build((first,))
        memory.defer_event(deferred, "sealed deferral")
        memory.process_event(last, PARAMS)
        result = correct_event(memory, first.event_id, EvidenceCorrection("answer", 1, "flip"), PARAMS)
        clean = build((replace(first, correct=1), last))
        for kc, replay in result.replay_chains.items():
            self.assertEqual([entry.recorded_weight for entry in replay], [1, 0, 1])
            self.assert_same_state(memory.get_state(kc), clean.get_state(kc))

    def test_invalid_unknown_and_conflicting_requests_do_not_mutate(self):
        source = event(0, 0)
        memory = build((source,))
        before = snapshot(memory)
        for target, change, error in (
                ("missing", EvidenceCorrection("answer", 1, "missing"), KeyError),
                (source.event_id, EvidenceCorrection("answer", 0, "no change"), ValueError),
                (source.event_id, EvidenceCorrection("timestamp", 1000, "no change"), ValueError)):
            with self.assertRaises(error):
                correct_event(memory, target, change, PARAMS)
            self.assertEqual(snapshot(memory), before)
        result = correct_event(memory, source.event_id,
                               EvidenceCorrection("answer", 1, "flip"), PARAMS)
        before = snapshot(memory)
        for target in (source.event_id, result.event.event_id):
            with self.assertRaises(ValueError):
                correct_event(memory, target, EvidenceCorrection("duplicate", reason="revoke"), PARAMS)
            self.assertEqual(snapshot(memory), before)


if __name__ == "__main__":
    unittest.main()
