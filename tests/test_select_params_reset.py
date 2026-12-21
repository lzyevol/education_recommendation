"""Constrained refit anchors and sample scoring without outer labels."""

import unittest

from experiments.reset_protocol import Interaction
from experiments.select_params_reset import _sample_score, anchored_l0
from src.knowledge.estimator import BKTParameters


class RefitTests(unittest.TestCase):
    def test_analytic_l0_anchor_and_declared_clipping(self):
        estimate, raw = anchored_l0(0.795, 0.05)
        self.assertAlmostEqual(raw, 0.595 / 0.75)
        self.assertEqual(estimate, raw)
        estimate, raw = anchored_l0(0.795, 0.30)
        self.assertGreater(raw, 0.95)
        self.assertEqual(estimate, 0.95)

    def test_first_200_sample_scores_from_prior(self):
        events = [Interaction(f"e:{i}", 1, i, (9,), 1, i + 1) for i in range(200)]
        params = BKTParameters(0.30, 0.05, 0.20, 0.05)
        count, loss, se, by_student = _sample_score(events, params)
        cold_probability = 0.30 * 0.95 + 0.70 * 0.20
        self.assertEqual(count, 200)
        self.assertAlmostEqual(loss / count, (1 - cold_probability) ** 2)
        self.assertAlmostEqual(se, 0.0)
        self.assertEqual(by_student[1][0], 200)

    def test_full_sample_uses_history_expired_from_capped_window(self):
        events = [Interaction("e:0", 1, 0, (9,), 1, 1)]
        events.extend(Interaction(f"e:{i}", 1, i, (10,), 1, i + 1)
                      for i in range(1, 200))
        events.append(Interaction("e:200", 1, 200, (9,), 1, 201))
        params = BKTParameters(0.30, 0.05, 0.20, 0.05)
        capped = _sample_score(events, params, history_mode="capped")
        full = _sample_score(events, params, history_mode="full")
        self.assertEqual(capped[0], full[0])
        self.assertLess(full[1], capped[1])


if __name__ == "__main__":
    unittest.main()
