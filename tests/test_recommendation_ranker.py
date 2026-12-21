"""Focused checks for the frozen Module ⑤ ranking order and eligibility."""

import unittest

from src.knowledge.estimator import BKTParameters
from src.recommendation.recommender import QuestionItem, rank_with_scores


PARAMS = BKTParameters(0.5, 0.05, 0.2, 0.1)


class RankerTests(unittest.TestCase):
    def test_primary_score_precedes_difficulty_and_exact_ties_use_item_id(self):
        items = (
            QuestionItem(30, (1,), 0.7),
            QuestionItem(10, (2,), 0.9),
            QuestionItem(20, (2,), 0.7),
            QuestionItem(15, (2,), 0.7),
            QuestionItem(40, (2,), 0.7),
        )
        # KC 1: p=.55, KC 2: p=.69.  KC 2 wins primary even at d=.9.
        ranked = rank_with_scores(items, {2: 0.7}, PARAMS, set())
        self.assertEqual([row.item.item_id for row in ranked], [15, 20, 40, 10, 30])
        self.assertAlmostEqual(ranked[0].predicted_correct, 0.69)
        self.assertAlmostEqual(ranked[0].score, -0.01)

    def test_multi_kc_prediction_averages_with_prior_for_unseen_kc(self):
        items = tuple(QuestionItem(i, (1, 2), 0.7) for i in range(5))
        ranked = rank_with_scores(items, {1: 0.7}, PARAMS, set())
        self.assertEqual(len(ranked), 5)
        self.assertAlmostEqual(ranked[0].predicted_correct, (0.69 + 0.55) / 2)
        self.assertEqual([row.item.item_id for row in ranked], list(range(5)))

    def test_exclusion_does_not_change_input_or_add_kc_cap(self):
        items = tuple(QuestionItem(i, (7,), 0.7) for i in range(7))
        mastery = {7: 0.5}
        answered = {0, 1}
        ranked = rank_with_scores(items, mastery, PARAMS, answered)
        self.assertEqual([row.item.item_id for row in ranked[:5]], [2, 3, 4, 5, 6])
        self.assertEqual(mastery, {7: 0.5})
        self.assertEqual(answered, {0, 1})

    def test_rejects_insufficient_pool_and_duplicate_question_ids(self):
        with self.assertRaises(ValueError):
            rank_with_scores((QuestionItem(1, (1,), 0.5),), {}, PARAMS, set())
        with self.assertRaises(ValueError):
            rank_with_scores(tuple(QuestionItem(1, (1,), 0.5) for _ in range(5)),
                             {}, PARAMS, set())


if __name__ == "__main__":
    unittest.main()
