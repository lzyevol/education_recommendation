"""Focused branch and replay checks for the frozen recommendation experiment."""

import unittest
from types import SimpleNamespace

from experiments.evaluate_recommendation import _Prefix, _churn, _next
from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.knowledge.estimator import BKTParameters, update
from src.recommendation.recommender import QuestionItem


PARAMS = BKTParameters(0.9, 0.05, 0.2, 0.15)


def event(qid: int, answer: int, kcs: tuple[int, ...] = (7,)):
    return SimpleNamespace(question_id=qid, correct=answer,
                           knowledge_point_ids=kcs)


class RecommendationReplayTests(unittest.TestCase):
    def test_scalar_update_matches_frozen_bkt(self):
        observation = KCObservation(
            student_id=1, question_id=1, knowledge_point_id=7,
            correct=0, timestamp_ms=1, fold=2, selectmask=1,
            is_repeat=0, source_file="test.csv", source_row=1, position=0)
        expected = update(observation, KnowledgeState(1, 7, 0.9), PARAMS)
        self.assertEqual(_next(0.9, 0, PARAMS), expected.state.mastery_probability)

    def test_probe_is_isolated_and_c_defers_first_reverse(self):
        prefix = _Prefix(1, PARAMS)
        prefix.observe(event(1, 1), (0.1,))
        prefix.observe(event(2, 1), (0.2,))
        before = prefix.mastery("C")
        history = tuple(prefix.observations)
        c_state, c_deferred = prefix.probe("C", (7,), (0.9,))
        refit_state, refit_deferred = prefix.probe("refit", (7,), (0.9,))
        self.assertEqual(c_deferred, 1)
        self.assertEqual(refit_deferred, 0)
        self.assertEqual(c_state[7], before[7])
        self.assertNotEqual(refit_state[7], before[7])
        self.assertEqual(prefix.mastery("C"), before)
        self.assertEqual(tuple(prefix.observations), history)
        self.assertEqual(prefix.c_count, 0)

    def test_e_reselects_old_observation_when_probe_changes_c_count(self):
        prefix = _Prefix(1, PARAMS)
        prefix.observe(event(1, 1), (0.1,))
        prefix.observe(event(2, 1), (0.2,))
        before = prefix.mastery("E")
        after, deferred = prefix.probe("E", (7,), (0.9,))
        self.assertEqual(deferred, 0)
        self.assertNotEqual(after[7], before[7])
        self.assertEqual(prefix.mastery("E"), before)
        self.assertEqual(prefix.c_count, 0)

    def test_churn_uses_sets(self):
        before = [QuestionItem(i, (7,), 0.7) for i in range(5)]
        after = [before[4], before[3], before[2],
                 QuestionItem(5, (7,), 0.7), QuestionItem(6, (7,), 0.7)]
        self.assertEqual(_churn(before, after), 0.4)


if __name__ == "__main__":
    unittest.main()
