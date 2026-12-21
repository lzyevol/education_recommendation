"""Per-KC initial states must survive cumulative updates and correction replay."""

import unittest
from dataclasses import replace

from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.data.learner_memory import LearnerMemory
from src.data.learning_event import LearningEvent
from src.evidence.evaluator import EvidenceDecision
from src.knowledge.estimator import BKTParameters, update
from src.memory.updater import EvidenceCorrection, correct_event, correct_evidence


PARAMS = BKTParameters(0.91, 0.05, 0.20, 0.15)


def event(index, answer, kcs=(0, 4, 7)):
    return LearningEvent(f"case-{index}", 8, index, kcs, answer, 1000 + index,
                         0, 1, "controlled.csv", 0, index)


class SystemPriorsTests(unittest.TestCase):
    def test_initial_mapping_is_copied_and_unknown_kc_falls_back(self):
        priors = {0: 0.0, 4: 0.95}
        memory = LearnerMemory(8, initial_mastery_by_kc=priors)
        priors[0] = 0.99
        priors.clear()
        first = memory.process_event(event(1, 1), PARAMS)
        self.assertEqual([step.prior_mastery for step in first], [0.0, 0.95, 0.91])
        second = memory.process_event(event(2, 0), PARAMS)
        for before, after in zip(first, second, strict=True):
            self.assertEqual(after.prior_mastery, before.state.mastery_probability)

    def test_invalid_mapping_rejected_before_any_update(self):
        for invalid in ({-1: 0.8}, {"1": 0.8}, {True: 0.8}, {1: True}, {1: -0.1},
                        {1: 1.5}, {1: float("nan")}, {1: float("inf")}, {1: "0.8"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                LearnerMemory(8, initial_mastery_by_kc=invalid)
        with self.assertRaises(TypeError):
            LearnerMemory(8, initial_mastery_by_kc=[(1, 0.8)])

    def test_multi_kc_edit_replays_from_each_prior_and_preserves_old_versions(self):
        memory = LearnerMemory(8, initial_mastery_by_kc={0: 0.55, 4: 0.89})
        original = (event(1, 1), event(2, 0), event(3, 0))
        for source in original:
            memory.process_event(source, PARAMS)
        old = {(v, kc): memory.state_at(v, kc) for v in range(4) for kc in (0, 4, 7)}
        corrected = correct_event(memory, original[1].event_id,
                                  EvidenceCorrection("answer", 1, "confirmed edit"), PARAMS)
        self.assertEqual(corrected.version, 4)
        expected = {kc: KnowledgeState(8, kc, value)
                    for kc, value in ((0, 0.55), (4, 0.89), (7, 0.91))}
        for source in (original[0], replace(original[1], correct=1), original[2]):
            for obs in KCObservation.from_learning_event(source):
                kc = obs.knowledge_point_id
                expected[kc] = update(obs, expected[kc], PARAMS).state
        self.assertEqual(memory.knowledge_states, expected)
        for kc, chain in corrected.replay_chains.items():
            self.assertEqual(chain[0].prior_state, old[1, kc])
            self.assertEqual(memory.state_at(4, kc), expected[kc])
        for key, before in old.items():
            self.assertEqual(memory.state_at(*key), before)

    def test_recorded_deferral_keeps_kc_prior_in_edit_and_revoke(self):
        source = event(1, 0, (0, 4))
        memory = LearnerMemory(8, initial_mastery_by_kc={0: 0.55, 4: 0.89})
        decisions = tuple(EvidenceDecision(source.event_id, kc, weight, "ordinary",
                                           "recorded", 0, None)
                          for kc, weight in ((0, 0), (4, 1)))
        record = memory.process_decisions(source, PARAMS, decisions)
        self.assertEqual([d.prior_state.mastery_probability for d in record.kc_decisions],
                         [0.55, 0.89])
        edited = correct_event(memory, source.event_id,
                               EvidenceCorrection("answer", 1, "teacher correction"), PARAMS)
        deferred = edited.replay_chains[0][0]
        self.assertEqual(deferred.recorded_weight, 0)
        self.assertEqual(deferred.next_state, KnowledgeState(8, 0, 0.55))
        self.assertEqual(edited.replay_chains[4][0].prior_state, KnowledgeState(8, 4, 0.89))
        later = event(2, 1, (0,))
        memory.process_event(later, PARAMS)
        correct_event(memory, later.event_id,
                      EvidenceCorrection("duplicate", reason="confirmed revoke"), PARAMS)
        self.assertEqual(memory.get_state(0), KnowledgeState(8, 0, 0.55))

    def test_single_evidence_revoke_returns_to_its_own_prior(self):
        memory = LearnerMemory(8, initial_mastery_by_kc={4: 0.74})
        steps = memory.process_event(event(1, 1, (4, 7)), PARAMS)
        correct_evidence(memory, steps[0].observation.evidence_id,
                         EvidenceCorrection("duplicate", reason="confirmed revoke"), PARAMS)
        self.assertEqual(memory.get_state(4), KnowledgeState(8, 4, 0.74))
        self.assertEqual(memory.get_state(7), steps[1].state)


if __name__ == "__main__":
    unittest.main()
