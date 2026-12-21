"""Capped state and provenance checks using generated events only."""

import unittest
from dataclasses import replace

from src.data.knowledge_state import KnowledgeState
from src.data.learning_event import LearningEvent
from src.knowledge.estimator import BKTParameters, predict_correct
from src.system.window import capped_states


PARAMS = BKTParameters(0.9145831513372646, 0.05, 0.20, 0.15)
PRIORS = {1: 0.8690846638618706, 2: 0.65, 3: 0.95}


def event(index, kcs=(1,)):
    return LearningEvent(
        event_id=f"attempt-{index}", student_id=7, question_id=index,
        knowledge_point_ids=kcs, correct=index % 2, timestamp_ms=10_000 + index,
        fold=0, selectmask=1, source_file="generated", source_row=index // 200,
        position=index % 200, window_index=index // 200,
    )


class SystemWindowTests(unittest.TestCase):
    def test_empty_history_after_only_event_is_revoked(self):
        states = capped_states([], PARAMS, PRIORS, student_id=7, kc_ids={1, 8})
        self.assertEqual(states[1], KnowledgeState(7, 1, PRIORS[1]))
        self.assertEqual(states[8], KnowledgeState(7, 8, PARAMS.initial_mastery))
        self.assertEqual(capped_states([], PARAMS, PRIORS), {})
        with self.assertRaises(ValueError):
            capped_states([], PARAMS, PRIORS, kc_ids={1})

    def test_first_warm_target_and_end_keep_only_last_199_events(self):
        events = [event(i) for i in range(201)]
        events[0] = event(0, (8,))
        events[1] = event(1, (1, 2, 3))
        events[199] = event(199, (2,))
        cold = capped_states(events, PARAMS, PRIORS, position=199)
        self.assertEqual(cold, capped_states(events[:199], PARAMS, PRIORS))
        self.assertEqual(cold[1], KnowledgeState(7, 1, PRIORS[1]))
        self.assertEqual(cold[8], KnowledgeState(7, 8, PARAMS.initial_mastery))
        warm = capped_states(events, PARAMS, PRIORS, position=200)
        self.assertEqual(warm, capped_states(events[:200], PARAMS, PRIORS))
        self.assertEqual({kc: s.observation_count for kc, s in warm.items()},
                         {1: 198, 2: 2, 3: 1, 8: 0})
        self.assertEqual(warm[1].last_updated_ms, events[198].timestamp_ms)
        self.assertEqual(warm[1].last_evidence_id, "generated:0:198:kc:1")
        self.assertEqual(warm[2].last_evidence_id, "generated:0:199:kc:2")
        self.assertEqual(warm[3].last_evidence_id, "generated:0:1:kc:3")
        self.assertEqual(warm[8], cold[8])
        self.assertEqual(capped_states(events, PARAMS, PRIORS),
                         capped_states(events, PARAMS, PRIORS, position=201))

    def test_same_key_exclusion_uses_ordered_kcs_and_ignores_answer(self):
        events = [event(i, (8,)) for i in range(198)]
        events.extend([
            replace(event(198, (2, 1)), question_id=20, timestamp_ms=10_200),
            replace(event(199, (1, 2)), question_id=20, timestamp_ms=10_200),
            replace(event(200, (1, 2)), question_id=20),
        ])
        before = capped_states(events, PARAMS, PRIORS, position=200)
        for kc in (1, 2):
            self.assertEqual(before[kc].observation_count, 1)
            self.assertEqual(before[kc].last_evidence_id, f"generated:0:198:kc:{kc}")
        events[200] = replace(events[200], correct=1)
        self.assertEqual(before, capped_states(events, PARAMS, PRIORS, position=200))
        end = capped_states(events, PARAMS, PRIORS)
        self.assertEqual(end[1].observation_count, 3)
        self.assertEqual(end[2].last_evidence_id, "generated:1:0:kc:2")

    def test_revoke_brings_an_unrelated_kc_into_end_without_renumbering_ids(self):
        events = [event(i) for i in range(201)]
        events[1] = event(1, (2,))
        events[150] = event(150, (3,))
        before = capped_states(events, PARAMS, PRIORS)
        after = capped_states(events[:150] + events[151:], PARAMS, PRIORS, kc_ids=before)
        self.assertEqual(before[2], KnowledgeState(7, 2, PRIORS[2]))
        self.assertEqual(after[2].last_evidence_id, "generated:0:1:kc:2")
        self.assertEqual(after[3], KnowledgeState(7, 3, PRIORS[3]))
        self.assertEqual(after[1], before[1])

    def test_targets_and_virtual_end_match_frozen_capped_scorer(self):
        from experiments.reset_protocol import Interaction, score_sequence

        events = [event(i, (1, 2) if i % 3 == 0 else (i % 5,)) for i in range(239)]
        events[200] = replace(event(200, (4,)), question_id=199, timestamp_ms=10_199)
        for history in (events, events[:201] + events[202:]):
            reference = [Interaction(e.event_id, e.student_id, e.question_id, e.knowledge_point_ids,
                                     e.correct, e.timestamp_ms) for e in history]
            # A new question key allows all KC predictions at END with no key exclusion.
            reference.append(Interaction("end", 7, 9999, tuple(range(5)), 0, 20_000))
            scores = score_sequence(reference, PARAMS, history_mode="capped", prior=PRIORS)
            for row in scores:
                states = capped_states(history, PARAMS, PRIORS, position=row["sequence_position"])
                for kc, count, probability in zip(row["knowledge_point_ids"], row["kc_history_counts"],
                                                   row["kc_predictions"], strict=True):
                    self.assertEqual(states[kc].observation_count, count)
                    self.assertAlmostEqual(predict_correct(states[kc], PARAMS), probability, delta=1e-12)

    def test_rejects_cross_student_history_ambiguous_ids_and_invalid_bounds(self):
        for events in ([event(0), replace(event(1), student_id=9)], [event(0), event(0)]):
            with self.assertRaises(ValueError):
                capped_states(events, PARAMS, PRIORS)
        for options in ({"position": -1}, {"position": 2}, {"position": True},
                        {"student_id": 8}, {"kc_ids": {2}}):
            with self.assertRaises(ValueError):
                capped_states([event(0)], PARAMS, PRIORS, **options)
