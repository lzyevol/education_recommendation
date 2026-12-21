import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.feasibility import repair
from experiments.feasibility.revision_baselines import Revision
from experiments.feasibility.validate_demo import check_trace, independent_count, write_validation
from src.data.kc_observation import KCObservation
from src.data.sources.synthetic import FAULTS, SyntheticSource
from src.data.sources.xes3g5m import XESSource
from src.memory import updater


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.events = tuple(SyntheticSource().iter_events(student_ids={7}))[:215]
        # Exercise a multi-KC event and a complete source ID containing colons.
        target = replace(self.events[201], knowledge_point_ids=(2, 3),
                         source_file="fixture:raw:table.csv")
        self.events = self.events[:201] + (target,) + self.events[202:]
        self.target = target
        self.params = repair.parameters("synthetic", 7)

    def test_complete_colon_id_resolves_to_whole_event(self):
        for observation in KCObservation.from_learning_event(self.target):
            parsed = repair.parse_revision(
                f"modify:{observation.evidence_id}:{1 - self.target.correct}", self.events)
            self.assertEqual(parsed, Revision("modify", self.target.event_id, 1 - self.target.correct))
            self.assertEqual(repair.parse_revision(f"revoke:{observation.evidence_id}", self.events),
                             Revision("revoke", self.target.event_id))
        self.assertEqual(repair.parse_revision(f"revoke:{self.target.event_id}", self.events),
                         Revision("revoke", self.target.event_id))

    def test_noop_missing_ambiguous_and_malformed_requests_are_rejected(self):
        evidence = KCObservation.from_learning_event(self.target)[0].evidence_id
        for text in (f"modify:{evidence}:{self.target.correct}",
                     f"modify:{evidence}:2", f"modify:{evidence}",
                     "revoke:missing", f"answer:{evidence}:1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                repair.parse_revision(text, self.events)
        with self.assertRaises(ValueError):
            repair.parse_revision(f"revoke:{evidence}", self.events + (self.target,))

    def test_evidence_listing_exposes_every_id_without_truncation(self):
        rows = repair.evidence_rows(self.events, 14)
        self.assertEqual(len(rows), 14)
        row = next(row for row in rows if row["event_id"] == self.target.event_id)
        self.assertEqual(row["evidence_ids"], [o.evidence_id for o in
                                               KCObservation.from_learning_event(self.target)])
        for identifier in row["evidence_ids"]:
            self.assertEqual(repair.parse_revision(f"revoke:{identifier}", self.events).event_id,
                             self.target.event_id)
        self.assertIn("window_index", row)
        self.assertEqual(row["source_row"], self.target.source_row)
        with self.assertRaises(ValueError):
            repair.evidence_rows(self.events, 0)

    def test_event_repair_reuses_existing_primitive_and_matches_independent_counts(self):
        revision = Revision("modify", self.target.event_id, 1 - self.target.correct)
        with patch.object(updater, "correct_evidence", wraps=updater.correct_evidence) as primitive:
            result = repair.run_repair(self.events, revision, self.params)
        self.assertEqual(primitive.call_count, 2 * (repair.REPEATS + 1))
        self.assertEqual(result["version"], len(self.events) + 1)
        self.assertEqual((result["affected_states"], result["total_states"]),
                         independent_count(self.events, revision, self.params))
        self.assertLessEqual(result["max_abs_difference"], 1e-12)
        self.assertTrue(result["consistency_pass"])
        self.assertEqual(len(result["repair_ms_samples"]), 5)
        self.assertGreaterEqual(result["repair_ms_p95"], result["repair_ms_median"])

    def test_revoke_preserves_surviving_domain_and_all_kc_trace(self):
        revision = Revision("revoke", self.target.event_id)
        result = repair.run_repair(self.events, revision, self.params)
        # Removed target is excluded; END replaces that one target in the count.
        self.assertEqual(result["total_states"], len(self.events) * 5)
        self.assertEqual((result["affected_states"], result["total_states"]),
                         independent_count(self.events, revision, self.params))
        version, evidence_ids = check_trace(self.events, revision, self.params)
        self.assertEqual(version, len(self.events) + 1)
        self.assertEqual(set(evidence_ids), {o.evidence_id for o in
                                           KCObservation.from_learning_event(self.target)})

    def test_two_sources_share_cli_arguments_and_pipeline(self):
        parser = argparse.ArgumentParser()
        repair.add_source_arguments(parser)
        left = vars(parser.parse_args(["--source", "xes3g5m", "--student", "7"]))
        right = vars(parser.parse_args(["--source", "synthetic", "--student", "7"]))
        self.assertEqual({k: v for k, v in left.items() if k != "source"},
                         {k: v for k, v in right.items() if k != "source"})
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "train_valid_sequences_quelevel.csv"
            fields = ["fold", "uid", "questions", "concepts", "responses", "timestamps", "selectmasks"]
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                for offset in range(0, len(self.events), 200):
                    window = self.events[offset:offset + 200]
                    writer.writerow({
                        "fold": 0, "uid": 7,
                        "questions": ",".join(str(e.question_id) for e in window),
                        "concepts": ",".join("_".join(map(str, e.knowledge_point_ids)) for e in window),
                        "responses": ",".join(str(e.correct) for e in window),
                        "timestamps": ",".join(str(e.timestamp_ms) for e in window),
                        "selectmasks": ",".join("1" for _ in window),
                    })
            factory = lambda name, **kwargs: (XESSource(path) if name == "xes3g5m"
                                               else SyntheticSource(**kwargs))
            with patch.object(repair, "create_source", side_effect=factory):
                for name in ("xes3g5m", "synthetic"):
                    source, events = repair.load_events(name, 7)
                    result = repair.run_repair(events, repair.default_revision(events), self.params)
                    self.assertTrue(result["consistency_pass"])
                    self.assertTrue(source.describe())

    def test_four_faults_are_declared_demonstrations_and_repairable(self):
        source = SyntheticSource(faults=FAULTS)
        events = tuple(source.iter_events(student_ids={7}))
        ledger = [row for row in source.fault_ledger if row["student_id"] == 7]
        self.assertEqual({row["kind"] for row in ledger}, set(FAULTS))
        for row in ledger:
            self.assertIn("demonstration/self-check only", row["purpose"])
            self.assertIn("not a platform error rate", row["purpose"])
            # Each physical injected observation is discoverable and revocable.
            revision = repair.parse_revision(f"revoke:{row['evidence_id']}", events)
            version, evidence_ids = check_trace(events, revision, self.params)
            self.assertEqual(version, len(events) + 1)
            self.assertIn(row["evidence_id"], evidence_ids)

    def test_validation_output_never_overwrites_existing_file(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "validation.json"
            write_validation(path, {"pass": True})
            with self.assertRaises(FileExistsError):
                write_validation(path, {"pass": False})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"pass": True})


if __name__ == "__main__":
    unittest.main()
