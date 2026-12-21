import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.data.kc_observation import KCObservation
from src.data.learner_memory import LearnerMemory
from src.data.sources import create_source
from src.data.sources.synthetic import FAULTS, SyntheticSource
from src.data.sources.xes3g5m import XESSource
from src.data.xes_loader import iter_xes_events
from src.knowledge.estimator import BKTParameters


class SourceTests(unittest.TestCase):
    def test_adapter_preserves_parser_records_and_physical_provenance(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "train_valid_sequences_quelevel.csv"
            rows = [
                dict(fold=0, uid=7, questions="11,-1,12", concepts="2_3,-1,4",
                     responses="1,-1,0", timestamps="1000,-1,1001", selectmasks="1,-1,1"),
                dict(fold=1, uid=7, questions="13", concepts="5", responses="1",
                     timestamps="1002", selectmasks="1"),
                dict(fold=0, uid=7, questions="14", concepts="6", responses="0",
                     timestamps="1003", selectmasks="1"),
            ]
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            expected = list(iter_xes_events(path, student_ids={7}, folds={0}))
            actual = list(XESSource(path).iter_events(student_ids={7}, folds={0}))
            self.assertEqual(actual, expected)
            self.assertEqual([(e.source_row, e.position, e.window_index) for e in actual],
                             [(0, 0, 0), (0, 2, 0), (2, 0, 2)])

    def test_synthetic_shape_and_filtered_ids_are_reproducible(self):
        source = create_source("synthetic")
        events = list(source.iter_events())
        self.assertEqual(len(events), 3000)
        self.assertEqual(set(Counter(e.student_id for e in events).values()), {300})
        self.assertEqual({kc for event in events for kc in event.knowledge_point_ids},
                         {1, 2, 3, 4, 5})
        self.assertEqual(list(source.iter_events(student_ids={7})),
                         [event for event in events if event.student_id == 7])
        self.assertEqual(events, list(SyntheticSource().iter_events()))
        ids = [observation.evidence_id for event in events
               for observation in KCObservation.from_learning_event(event)]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue({"user", "item", "skill", "score", "ts"} <=
                        set(next(source.iter_rows())))
        self.assertEqual(source.fault_ledger, ())

    def test_four_faults_have_physical_records_and_auditable_evidence(self):
        source = SyntheticSource(faults=FAULTS)
        events = list(source.iter_events())
        by_id = {event.event_id: event for event in events}
        self.assertEqual(len(by_id), 3000)
        self.assertEqual(Counter(item["kind"] for item in source.fault_ledger),
                         dict.fromkeys(FAULTS, 10))
        for item in source.fault_ledger:
            event = by_id[item["event_id"]]
            self.assertEqual(item["evidence_id"],
                             KCObservation.from_learning_event(event)[0].evidence_id)
            if item["kind"] == "answer":
                self.assertEqual(item["after"]["score"], 1 - item["before"]["score"])
            elif item["kind"] == "duplicate":
                previous = events[item["source_row"] - 1]
                self.assertNotEqual(event.event_id, previous.event_id)
                self.assertEqual((event.question_id, event.knowledge_point_ids,
                                  event.timestamp_ms, event.correct),
                                 (previous.question_id, previous.knowledge_point_ids,
                                  previous.timestamp_ms, previous.correct))
            elif item["kind"] == "timestamp":
                self.assertLess(event.timestamp_ms, events[item["source_row"] - 1].timestamp_ms)
            else:
                alias_target = by_id[item["alias_of"]]
                self.assertNotEqual(alias_target.question_id, event.question_id)
                self.assertNotEqual(alias_target.event_id, event.event_id)

    def test_all_faults_can_enter_existing_unweighted_memory(self):
        source = SyntheticSource(faults=FAULTS)
        memory = LearnerMemory(7)
        for event in source.iter_events(student_ids={7}):
            memory.process_event(event, BKTParameters(guess=.20, transition=.05, slip=.15))
        self.assertEqual(memory.memory_version, 300)
        self.assertEqual(sum(state.observation_count for state in memory.knowledge_states.values()), 300)
        self.assertEqual(len(memory.knowledge_states), 5)

    def test_ledger_is_independent_of_caller_mutation(self):
        source = SyntheticSource(faults="answer,alias")
        source.fault_ledger[0]["after"]["score"] = -1
        self.assertIn(source.fault_ledger[0]["after"]["score"], (0, 1))
        row = next(source.iter_rows())
        row["score"] = -1
        self.assertIn(next(source.iter_rows())["score"], (0, 1))

    def test_invalid_source_fault_and_non_development_access_fail(self):
        with self.assertRaises(ValueError):
            create_source("unknown")
        with self.assertRaises(ValueError):
            SyntheticSource(faults=("unrecognized",))
        with self.assertRaises(ValueError):
            XESSource("test_quelevel.csv")
        for source in (SyntheticSource(), XESSource()):
            with self.assertRaises(ValueError):
                list(source.iter_events(folds={-1}))
            with self.assertRaises(ValueError):
                list(source.iter_events(folds={4}))
            with self.assertRaises(ValueError):
                list(source.iter_events(max_rows=-1))


if __name__ == "__main__":
    unittest.main()
