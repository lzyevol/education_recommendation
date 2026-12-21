import unittest
from dataclasses import replace

from experiments.feasibility.revision_baselines import (
    ReplayEvent, Revision, full_replay, load_frozen_parameters,
    replay_revision,
)
from src.knowledge.estimator import BKTParameters


UID = 7
PARAMS = BKTParameters(initial_mastery=0.5, transition=0.05,
                       guess=0.20, slip=0.15)


def event(i, *, kcs=(99,), correct=1, question=None, timestamp=None):
    return ReplayEvent(
        event_id=f"synthetic:{i}", student_id=UID,
        question_id=1000 + i if question is None else question,
        kcs=kcs, correct=correct,
        timestamp=1000 + i if timestamp is None else timestamp,
        original_position=i, source_file="synthetic.csv",
        source_row=i, source_position=0,
    )


def history(n, overrides=None):
    overrides = overrides or {}
    return tuple(overrides.get(i, event(i)) for i in range(n))


def manual_step(prior, answer):
    guess, slip, transition = 0.20, 0.15, 0.05
    predicted = prior * (1 - slip) + (1 - prior) * guess
    posterior = (prior * (1 - slip) / predicted if answer else
                 prior * slip / (1 - predicted))
    return posterior + (1 - posterior) * transition


class FullReplayTests(unittest.TestCase):
    def test_identical_input_is_deterministic_and_cold_prefix(self):
        events = history(201, {1: event(1, kcs=(10,), correct=1)})
        left = full_replay(events, student_id=UID, params=PARAMS)
        right = full_replay(events, student_id=UID, params=PARAMS)
        self.assertEqual(left.kcs, right.kcs)
        self.assertEqual(left.targets, right.targets)
        self.assertEqual(left.terminal, right.terminal)
        self.assertTrue(all(target.mastery == (0.5, 0.5)
                            for target in left.targets[:200]))
        self.assertEqual(left.targets[200].history_counts[left.kcs.index(10)], 1)
        self.assertEqual(left.cost.history_events_examined, 398)

    def test_independent_hand_calculation_and_source_trace(self):
        events = history(201, {
            1: event(1, kcs=(10,), correct=1),
            2: event(2, kcs=(10,), correct=0),
            200: event(200, kcs=(10,), correct=1),
        })
        result = full_replay(events, student_id=UID, params=PARAMS)
        expected = manual_step(manual_step(0.5, 1), 0)
        self.assertAlmostEqual(result.state("synthetic:200", 10), expected, places=15)
        self.assertEqual(result.targets[200].history_counts[result.kcs.index(10)], 2)
        sources = result.provenance("synthetic:200", 10)
        self.assertEqual([source.event_id for source in sources],
                         ["synthetic:1", "synthetic:2"])
        self.assertEqual((sources[0].source_file, sources[0].source_row,
                          sources[0].content_version), ("synthetic.csv", 1, 0))
        self.assertEqual(result.cost.replayed_events, 398)
        self.assertEqual(result.cost.bkt_updates, 398)

    def test_modify_first_middle_and_last_positions(self):
        events = history(202, {
            100: event(100, kcs=(10,), correct=1),
            200: event(200, kcs=(10,), correct=0),
            201: event(201, kcs=(10,), correct=1),
        })
        first = replay_revision(events, student_id=UID, params=PARAMS,
                                revision=Revision("modify", events[0].event_id, 0))
        self.assertEqual(first.before.targets, first.after.targets)
        self.assertEqual(first.before.terminal, first.after.terminal)

        middle = replay_revision(events, student_id=UID, params=PARAMS,
                                 revision=Revision("modify", events[100].event_id, 0))
        self.assertNotEqual(middle.before.state(events[200].event_id, 10),
                            middle.after.state(events[200].event_id, 10))
        self.assertEqual(middle.after.version, 1)
        self.assertEqual(middle.before.version, 0)
        self.assertEqual(middle.after.events[100].content_version, 1)
        self.assertEqual(middle.before.events[100].correct, 1)
        self.assertEqual(middle.after.events[100].correct, 0)

        last = replay_revision(events, student_id=UID, params=PARAMS,
                               revision=Revision("modify", events[-1].event_id, 0))
        self.assertEqual(last.before.targets, last.after.targets)
        self.assertNotEqual(last.before.terminal.mastery,
                            last.after.terminal.mastery)

    def test_modify_last_event_at_length_200_changes_terminal_only(self):
        events = history(200, {199: event(199, kcs=(10,), correct=1)})
        pair = replay_revision(events, student_id=UID, params=PARAMS,
                               revision=Revision("modify", events[-1].event_id, 0))
        self.assertEqual(pair.before.targets, pair.after.targets)
        self.assertNotEqual(pair.before.state(f"END_{UID}", 10),
                            pair.after.state(f"END_{UID}", 10))
        self.assertEqual(pair.before.terminal.effective_position, 200)

    def test_revoke_reindexes_window_and_keeps_stable_target_ids(self):
        events = history(205, {100: event(100, kcs=(10,), correct=1),
                               200: event(200, kcs=(10,), correct=0)})
        pair = replay_revision(events, student_id=UID, params=PARAMS,
                               revision=Revision("revoke", events[100].event_id))
        self.assertNotIn(events[100].event_id, pair.surviving_ids)
        self.assertEqual(pair.after.targets[199].event_id, events[200].event_id)
        self.assertEqual(pair.after.targets[199].original_position, 200)
        self.assertEqual(pair.after.targets[199].effective_position, 199)
        self.assertNotEqual(pair.before.state(events[200].event_id, 10), 0.5)
        self.assertEqual(pair.after.state(events[200].event_id, 10), 0.5)
        self.assertEqual(pair.after.terminal.effective_position, 204)

    def test_revoke_only_event_leaves_terminal_prior(self):
        events = (event(0, kcs=(10, 11)),)
        pair = replay_revision(events, student_id=UID, params=PARAMS,
                               revision=Revision("revoke", events[0].event_id))
        self.assertEqual(pair.after.events, ())
        self.assertEqual(pair.after.targets, ())
        self.assertEqual(pair.after.kcs, (10, 11))
        self.assertEqual(pair.after.terminal.mastery, (0.5, 0.5))
        self.assertEqual(pair.after.cost.bkt_updates, 0)
        self.assertEqual(pair.after.provenance(f"END_{UID}", 10), ())

    def test_multi_kc_revision_and_duplicate_ids(self):
        events = history(201, {1: event(1, kcs=(10, 11), correct=1),
                               200: event(200, kcs=(10, 11), correct=0)})
        pair = replay_revision(events, student_id=UID, params=PARAMS,
                               revision=Revision("modify", events[1].event_id, 0))
        for kc in (10, 11):
            self.assertNotEqual(pair.before.state(events[200].event_id, kc),
                                pair.after.state(events[200].event_id, kc))
        self.assertEqual(pair.after.state(events[200].event_id, 10),
                         pair.after.state(events[200].event_id, 11))
        with self.assertRaisesRegex(ValueError, "duplicate event_id"):
            full_replay((events[0], replace(events[1], event_id=events[0].event_id)),
                        student_id=UID, params=PARAMS)
        with self.assertRaisesRegex(ValueError, "distinct"):
            event(0, kcs=(10, 10))

    def test_same_key_history_is_excluded_even_after_answer_modify(self):
        target = event(200, kcs=(10,), question=777, timestamp=7777)
        source = event(2, kcs=(10,), question=777, timestamp=7777)
        events = history(201, {2: source, 200: target})
        pair = replay_revision(events, student_id=UID, params=PARAMS,
                               revision=Revision("modify", source.event_id, 0))
        self.assertEqual(pair.before.state(target.event_id, 10), 0.5)
        self.assertEqual(pair.after.state(target.event_id, 10), 0.5)
        self.assertEqual(pair.after.provenance(target.event_id, 10), ())
        self.assertNotEqual(pair.before.state(f"END_{UID}", 10),
                            pair.after.state(f"END_{UID}", 10))

    def test_source_order_is_kept_when_timestamps_decrease(self):
        events = history(201, {1: event(1, kcs=(10,), correct=1, timestamp=3000),
                               2: event(2, kcs=(10,), correct=0, timestamp=2000),
                               200: event(200, kcs=(10,))})
        result = full_replay(events, student_id=UID, params=PARAMS)
        self.assertAlmostEqual(result.state(events[200].event_id, 10),
                               manual_step(manual_step(0.5, 1), 0), places=15)
        self.assertEqual([item.event_id for item in result.provenance(
            events[200].event_id, 10)], [events[1].event_id, events[2].event_id])

    def test_all_five_outer_parameter_rows_belong_to_source_dev_folds(self):
        assignments, parameters = load_frozen_parameters()
        self.assertEqual(set(parameters), set(range(5)))
        self.assertEqual(len(assignments), 11563)
        self.assertAlmostEqual(parameters[4].initial_mastery,
                               0.9152858947477807, places=15)
        for params in parameters.values():
            self.assertEqual((params.guess, params.transition, params.slip),
                             (0.20, 0.05, 0.15))

    def test_terminal_id_is_reserved_and_state_keys_are_stable(self):
        bad = replace(event(0), event_id=f"END_{UID}")
        with self.assertRaisesRegex(ValueError, "terminal ID"):
            full_replay((bad,), student_id=UID, params=PARAMS)
        events = (event(0, kcs=(10,)), event(1, kcs=(11,)))
        pair = replay_revision(events, student_id=UID, params=PARAMS,
                               revision=Revision("revoke", events[0].event_id))
        keys = {key for key, _, _ in pair.after.iter_states()}
        self.assertIn((UID, 10, 1), keys)
        self.assertIn((UID, 10, "END"), keys)
        self.assertNotIn((UID, 10, 0), keys)


if __name__ == "__main__":
    unittest.main()
