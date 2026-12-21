"""Small exact checks for the window-local WO-09 replay."""

import random
import unittest

from experiments.reset_protocol import Interaction, score_sequence
from experiments.window_scorer import _posterior
from experiments.wo09_engine import _replay_kc, score_student
from src.knowledge.estimator import BKTParameters


PARAMS = BKTParameters(0.7, 0.05, 0.2, 0.15)


def event(position, *, kcs=(1,), answer=1, qid=None, timestamp=None):
    return Interaction(str(position), 42, position + 1 if qid is None else qid,
                       kcs, answer, position + 1 if timestamp is None else timestamp)


class WO09EngineTests(unittest.TestCase):
    def test_a_matches_frozen_replay_and_199_boundary(self):
        events = [event(i, answer=i % 3 != 0) for i in range(202)]
        # This matching historical key lies at the left edge of target 200's
        # window and is excluded; for target 201 it has slid out.
        events[1] = event(1, answer=1, qid=500, timestamp=500)
        events[200] = event(200, answer=0, qid=500, timestamp=500)
        actual = list(score_student(events, PARAMS))
        reference = list(score_sequence(events, PARAMS, history_mode="capped"))
        self.assertEqual(len(actual), 202)
        for observed, expected in zip(actual, reference):
            self.assertEqual(observed["event_id"], expected["event_id"])
            self.assertEqual(observed["kc_history_counts"], expected["kc_history_counts"])
            self.assertAlmostEqual(observed["predictions"]["A"], expected["prediction"], places=15)
        self.assertEqual(actual[199]["eligible_updates"], 0)
        self.assertEqual(actual[200]["kc_history_counts"], (198,))
        self.assertEqual(actual[201]["kc_history_counts"], (199,))

    def test_raw_conflicts_are_window_local_and_skips_do_not_transition(self):
        # First 1,1->0 is C; subsequent 0 while active is sustained;
        # returning 1 clears reference, enabling a later 0,0->1 D trigger.
        answers = (1, 1, 0, 0, 1, 0, 0, 1)
        observations = [(i, answer, (i, (1,), i))
                        for i, answer in enumerate(answers)]
        replay = _replay_kc(observations, PARAMS, ("A", "B", "C", "D"))
        self.assertEqual((replay.c_first, replay.d_first), (1, 1))
        self.assertNotEqual(replay.states["A"], replay.states["B"])
        # C skips exactly the first conflicting 0, including its transition.
        state = PARAMS.initial_mastery
        for i, answer in enumerate(answers):
            if i == 2:
                continue
            probability = state * (1 - PARAMS.slip) + (1 - state) * PARAMS.guess
            state = _posterior(state, probability, answer, PARAMS)
        self.assertAlmostEqual(replay.states["C"], state, places=15)

    def test_multi_kc_target_is_scored_before_its_answer(self):
        events = [event(i, kcs=(1000 + i,)) for i in range(196)]
        events += [event(196, kcs=(1,), answer=1),
                   event(197, kcs=(1,), answer=1),
                   event(198, kcs=(1,), answer=0),
                   event(199, kcs=(1, 2), answer=0),
                   event(200, kcs=(1, 2), answer=1)]
        actual = list(score_student(events, PARAMS,
                                    modes=("A", "B", "C", "D", "E"),
                                    rng=random.Random(20261128)))[200]
        reference = list(score_sequence(events, PARAMS, history_mode="capped"))[200]
        self.assertEqual(actual["kc_history_counts"], (4, 1))
        self.assertEqual(actual["deferred"], {"A": 0, "B": 1,
                                              "C": 1, "D": 0, "E": 1})
        self.assertEqual(actual["kc_predictions"]["A"], reference["kc_predictions"])
        self.assertEqual(actual["predictions"]["B"], actual["predictions"]["C"])
        self.assertEqual(actual["predictions"]["A"], actual["predictions"]["D"])
        self.assertEqual(actual["correct"], 1)

    def test_e_matches_c_separately_as_window_slides(self):
        events = [event(i, kcs=(1000 + i,)) for i in range(202)]
        events[1] = event(1, kcs=(1,), answer=1)
        events[2] = event(2, kcs=(1,), answer=1)
        events[3] = event(3, kcs=(1,), answer=0)
        modes = ("A", "B", "C", "D", "E")
        first = list(score_student(events, PARAMS, modes=modes,
                                   rng=random.Random(20261128)))[200:202]
        second = list(score_student(events, PARAMS, modes=modes,
                                    rng=random.Random(20261128)))[200:202]
        self.assertEqual(first, second)
        self.assertEqual([row["deferred"]["C"] for row in first], [1, 0])
        self.assertEqual([row["deferred"]["E"] for row in first], [1, 0])
        self.assertTrue(all(row["deferred"]["B"] ==
                            row["deferred"]["C"] + row["deferred"]["D"]
                            for row in first))


if __name__ == "__main__":
    unittest.main()
