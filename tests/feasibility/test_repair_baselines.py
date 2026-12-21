import unittest

from experiments.feasibility.repair_baselines import (
    CHECKPOINT_INTERVAL, measure_normal_append, measure_peak_traced_bytes,
    prepare, repair,
)
from experiments.feasibility.revision_baselines import Revision
from tests.feasibility.test_full_replay import PARAMS, UID, event, history


MODES = ("B1", "B2", "B3", "B4")


def all_results(events, revision):
    return {mode: repair(prepare(events, student_id=UID, params=PARAMS,
                                 mode=mode), revision)
            for mode in MODES}


def terminal_results(events, revision):
    return {mode: repair(prepare(events, student_id=UID, params=PARAMS,
                                 mode=mode, scope="terminal"), revision)
            for mode in MODES}


def assert_same_as_b1(test, results):
    reference = results["B1"].after
    reference_rows = {key: (value, count)
                      for key, value, count in reference.iter_states()}
    for mode in MODES[1:]:
        candidate = results[mode].after
        rows = {key: (value, count)
                for key, value, count in candidate.iter_states()}
        test.assertEqual(set(rows), set(reference_rows), mode)
        for key, (value, count) in rows.items():
            test.assertLessEqual(abs(value - reference_rows[key][0]), 1e-12,
                                 (mode, key))
            test.assertEqual(count, reference_rows[key][1], (mode, key))
        test.assertEqual([e.event_id for e in candidate.events],
                         [e.event_id for e in reference.events], mode)


class RepairBaselineTests(unittest.TestCase):
    def test_checkpoint_interval_is_frozen_at_16(self):
        self.assertEqual(CHECKPOINT_INTERVAL, 16)

    def test_revoke_left_boundary_admits_nonrevoked_kc(self):
        events = history(202, {
            1: event(1, kcs=(11,), correct=1),
            100: event(100, kcs=(10,), correct=1),
        })
        results = all_results(events, Revision("revoke", events[100].event_id))
        assert_same_as_b1(self, results)
        b1 = results["B1"]
        kc11 = 0.8190476190476189
        self.assertAlmostEqual(b1.before.state(events[200].event_id, 11), kc11)
        self.assertEqual(b1.after.state(events[200].event_id, 11), 0.5)
        self.assertEqual(b1.before.state(events[201].event_id, 11), 0.5)
        self.assertAlmostEqual(b1.after.state(events[201].event_id, 11), kc11)
        self.assertEqual([source.event_id for source in b1.after.provenance(
            events[201].event_id, 11)], [events[1].event_id])
        self.assertEqual(b1.cost.bkt_updates, 398)
        self.assertEqual(b1.after.targets[199].event_id, events[200].event_id)
        self.assertEqual(len({key for key, _, _ in b1.after.iter_states()}), 606)
        self.assertIn(11, results["B3"].after.kcs)
        self.assertNotEqual(b1.before.state(events[201].event_id, 11),
                            results["B3"].after.state(events[201].event_id, 11))

    def test_modify_invalidates_checkpoints_after_changed_answer(self):
        events = history(201, {100: event(100, kcs=(10,), correct=1),
                               200: event(200, kcs=(10,), correct=1)})
        results = all_results(events, Revision("modify", events[100].event_id, 0))
        assert_same_as_b1(self, results)
        for mode in MODES:
            after = results[mode].after
            self.assertAlmostEqual(after.state(events[200].event_id, 10), 0.2)
            self.assertAlmostEqual(after.state(f"END_{UID}", 10),
                                   0.5393939393939393)
        self.assertGreater(results["B2"].cost.bkt_updates, 0)
        self.assertGreater(results["B4"].cost.bkt_updates, 0)

    def test_same_key_leakage_affects_real_target_and_terminal_differently(self):
        source = event(2, kcs=(10,), correct=1, question=777, timestamp=7777)
        target = event(200, kcs=(10,), correct=1, question=777, timestamp=7777)
        events = history(201, {2: source, 200: target})
        results = all_results(events, Revision("modify", source.event_id, 0))
        assert_same_as_b1(self, results)
        for mode in MODES:
            self.assertEqual(results[mode].after.state(target.event_id, 10), 0.5)
            self.assertEqual(results[mode].after.provenance(target.event_id, 10), ())
        self.assertNotEqual(results["B1"].before.terminal.mastery,
                            results["B1"].after.terminal.mastery)

    def test_first_middle_last_modify_and_empty_revoke(self):
        events = history(201, {100: event(100, kcs=(10,), correct=1),
                               200: event(200, kcs=(10,), correct=1)})
        for position in (0, 100, 200):
            with self.subTest(position=position):
                revision = Revision("modify", events[position].event_id,
                                    1 - events[position].correct)
                results = all_results(events, revision)
                assert_same_as_b1(self, results)
                terminal = terminal_results(events, revision)
                reference = terminal["B1"].after
                for mode in MODES[1:]:
                    self.assertEqual(terminal[mode].after.history_counts,
                                     reference.history_counts)
                    self.assertTrue(all(abs(a - b) <= 1e-12
                                        for a, b in zip(terminal[mode].after.mastery,
                                                        reference.mastery)))
        one = (event(0, kcs=(10, 11)),)
        results = all_results(one, Revision("revoke", one[0].event_id))
        assert_same_as_b1(self, results)
        for mode in MODES:
            self.assertEqual(results[mode].after.targets, ())
            self.assertEqual(results[mode].after.terminal.mastery, (0.5, 0.5))

    def test_multiple_kc_observations_and_duplicate_id_rejected(self):
        events = history(201, {2: event(2, kcs=(10, 11), correct=1),
                               200: event(200, kcs=(10, 11), correct=0)})
        results = all_results(events, Revision("modify", events[2].event_id, 0))
        assert_same_as_b1(self, results)
        for mode in MODES:
            self.assertEqual(results[mode].after.state(events[200].event_id, 10),
                             results[mode].after.state(events[200].event_id, 11))
        duplicate = (event(0), event(0))
        for mode in MODES:
            with self.assertRaisesRegex(ValueError, "duplicate event_id"):
                prepare(duplicate, student_id=UID, params=PARAMS, mode=mode)

    def test_terminal_workload_only_builds_and_repairs_end(self):
        events = history(301, {100: event(100, kcs=(10,), correct=1),
                               300: event(300, kcs=(10,), correct=0)})
        early = Revision("modify", events[0].event_id, 0)
        late = Revision("modify", events[300].event_id, 1)
        for mode in MODES:
            full_prepared = prepare(events, student_id=UID, params=PARAMS,
                                    mode=mode, scope="all")
            end_prepared = prepare(events, student_id=UID, params=PARAMS,
                                   mode=mode, scope="terminal")
            self.assertEqual(end_prepared.before.targets, ())
            self.assertLess(end_prepared.build.storage.total_bytes,
                            full_prepared.build.storage.total_bytes)
            result = repair(end_prepared, late)
            reference = repair(prepare(events, student_id=UID, params=PARAMS,
                                       mode="B1", scope="terminal"), late)
            self.assertEqual(result.after.history_counts,
                             reference.after.history_counts)
            self.assertTrue(all(abs(a - b) <= 1e-12
                                for a, b in zip(result.after.mastery,
                                                reference.after.mastery)))
            self.assertLessEqual(result.cost.history_events_examined, 199)
            if mode != "B1":
                unaffected = repair(end_prepared, early)
                self.assertEqual(unaffected.cost.bkt_updates, 0)
                self.assertEqual(unaffected.cost.history_events_examined, 0)

    def test_checkpoint_valid_prefix_can_reduce_replay_updates(self):
        events = history(250, {i: event(i, kcs=(10,), correct=i % 2)
                               for i in range(250)})
        revision = Revision("modify", events[225].event_id,
                            1 - events[225].correct)
        results = terminal_results(events, revision)
        reference = results["B1"].after
        for mode in MODES[1:]:
            self.assertTrue(all(abs(a - b) <= 1e-12
                                for a, b in zip(results[mode].after.mastery,
                                                reference.mastery)))
        self.assertLess(results["B2"].cost.bkt_updates,
                        results["B1"].cost.bkt_updates)
        self.assertLess(results["B4"].cost.bkt_updates,
                        results["B3"].cost.bkt_updates)

    def test_build_storage_append_and_peak_memory_are_measurable(self):
        events = history(205)
        new_event = event(205)
        for mode in MODES:
            prepared = prepare(events, student_id=UID, params=PARAMS,
                               mode=mode, scope="terminal")
            self.assertGreater(prepared.build.elapsed_ns, 0)
            self.assertGreater(prepared.build.storage.total_bytes, 0)
            append = measure_normal_append(prepared, new_event)
            self.assertFalse(append.new_kc)
            self.assertGreaterEqual(append.bkt_updates, 0)
            self.assertGreater(append.added_serialized_bytes, 0)
        prepared = prepare(events, student_id=UID, params=PARAMS,
                           mode="B3", scope="terminal")
        result, peak = measure_peak_traced_bytes(lambda: repair(
            prepared, Revision("modify", events[-1].event_id, 0)))
        self.assertEqual(result.mode, "B3")
        self.assertGreater(peak, 0)


if __name__ == "__main__":
    unittest.main()
