"""The fixed first-200 prefix has one anchored prediction per outer fold."""

import unittest
from math import fsum

from experiments.phase_a_step2_preflight import _prefix_brier
from experiments.reset_protocol import Interaction, score_sequence
from src.knowledge.estimator import BKTParameters


class Step2PrefixTests(unittest.TestCase):
    def test_analytic_prefix_loss_matches_full_scorer_with_multiple_kcs(self):
        params = BKTParameters(0.915, 0.05, 0.20, 0.15)
        events = [Interaction(f"e:{i}", 7, i, (3, 4) if i % 3 else (3,),
                              i % 2, i + 1) for i in range(200)]
        scored = list(score_sequence(events, params, history_mode="full"))
        prediction = params.guess + (1 - params.guess - params.slip) * params.initial_mastery
        self.assertTrue(all(row["min_history"] == 0 and
                            row["prediction"] == prediction for row in scored))
        replay_loss = fsum((row["prediction"] - row["correct"]) ** 2 for row in scored)
        analytic_loss = _prefix_brier(len(events), sum(event.correct for event in events),
                                      prediction)
        self.assertAlmostEqual(replay_loss, analytic_loss, places=12)


if __name__ == "__main__":
    unittest.main()
