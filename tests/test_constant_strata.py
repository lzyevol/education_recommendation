"""Small exact checks for the constant-baseline sufficient statistics."""

import unittest

from experiments.constant_strata import _summary, history_bucket


class ConstantStrataTests(unittest.TestCase):
    def test_five_history_buckets(self):
        self.assertEqual([history_bucket(x) for x in (0, 1, 2, 3, 5, 6, 199)],
                         ["0", "1", "2", "3-5", "3-5", "6+", "6+"])

    def test_auc_uses_fold_scores_and_ties(self):
        # Two observations tied at .2: one positive, one negative.
        counts = [[2, 1], [2, 2], [0, 0], [0, 0], [0, 0]]
        result = _summary(counts, [0.2, 0.8, 0.8, 0.8, 0.8])
        self.assertEqual(result["count"], 4)
        self.assertAlmostEqual(result["auc"], 2.5 / 3)
        self.assertAlmostEqual(result["brier"],
                               ((1 - .2) ** 2 + .2 ** 2 + 2 * (1 - .8) ** 2) / 4)


if __name__ == "__main__":
    unittest.main()
