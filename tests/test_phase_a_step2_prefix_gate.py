"""Fixed-prefix comparison uses the same event set in both history modes."""

import unittest

from experiments.phase_a_step2_prefix_gate import _student_prefix
from experiments.reset_protocol import Interaction
from src.knowledge.estimator import BKTParameters


class PrefixGateTests(unittest.TestCase):
    def test_first_200_multi_kc_targets_match_exactly(self):
        events = [Interaction(f"e:{index}", 7, index, (3, 4), index % 2, index + 1)
                  for index in range(201)]
        params = BKTParameters(0.915, 0.05, 0.20, 0.15)
        count, positive, difference = _student_prefix(events, params)
        self.assertEqual((count, positive, difference), (200, 100, None))


if __name__ == "__main__":
    unittest.main()
