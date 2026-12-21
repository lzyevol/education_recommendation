"""Run the same public service workflow over two independent Store backends."""

import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from src.data.kc_observation import KCObservation
from src.system.service import LearningSystem
from src.system.sqlite_store import SQLiteStore
from src.system.store import Store


class _DictStore:
    """Test-only backend holding immutable journals by student."""

    def __init__(self):
        self.source = None
        self.digests = {}
        self.journals = {}

    def dataset(self):
        return self.source

    def digest(self, uid):
        return self.digests.get(uid)

    def insert(self, dataset, uid, digest, log):
        if self.source not in (None, dataset) or self.digest(uid) not in (None, digest):
            raise ValueError("source or input changed")
        if uid not in self.journals:
            self.source = dataset
            self.digests[uid] = digest
            self.journals[uid] = log

    def load(self, uid):
        return self.journals[uid]

    def locate(self, evidence_id):
        matches = [(uid, event.event_id) for uid, journal in self.journals.items()
                   for event in journal.events for obs in KCObservation.from_learning_event(event)
                   if obs.evidence_id == evidence_id]
        if len(matches) != 1:
            raise ValueError("expected one original evidence record")
        return matches[0]

    def append(self, uid, expected_version, edit, changes):
        log = self.load(uid)
        if expected_version != log.version or not changes:
            raise ValueError("stale or empty revision")
        updated = {delta.state.knowledge_point_id: delta.state for delta in changes}
        self.journals[uid] = replace(log, edits=(*log.edits, edit),
                                     deltas=(*log.deltas, changes), current=log.current | updated)

    def counts(self):
        return dict(students=len(self.journals),
                    events=sum(len(log.events) for log in self.journals.values()),
                    versions=sum(log.version for log in self.journals.values()))


class StoreContractTests(unittest.TestCase):
    def _workflow(self, store: Store):
        service = LearningSystem(store)
        first = service.ingest("synthetic", student_ids={7})
        self.assertEqual(first["inserted"], 300)
        self.assertEqual(service.ingest("synthetic", student_ids={7}), dict(first, inserted=0))
        views = ("capped", "cumulative")
        before = {key: service.state(7, view=key) for key in views}
        self.assertNotEqual(before["capped"]["states"], before["cumulative"]["states"])
        original = before["capped"]["recent"][-1]
        args = (original["evidence_ids"][0], "modify", str(1 - original["correct"]), "核对原作答")
        previews = {key: service.correct(*args, preview=True, view=key) for key in views}
        self.assertEqual(store.counts(), dict(students=1, events=300, versions=300))
        committed = service.correct(*args, expected_version=300)
        self.assertEqual(committed, dict(previews["capped"], preview=False))
        self.assertEqual(service.correct(*args), dict(committed, repeated=True))
        reimport = service.ingest("synthetic", student_ids={7})
        self.assertEqual(reimport, dict(first, inserted=0, versions=301))
        after = {key: service.state(7, view=key) for key in views}
        for key in views:
            self.assertEqual(service.state(7, view=key, version=300), before[key])
            for field in ("states", "revision", "version", "model"):
                self.assertEqual(after[key][field], previews[key][field])
        trace = service.trace(7, 301)
        self.assertEqual(trace["event_id"], original["event_id"])
        self.assertTrue(trace["replay_chains"])
        return first, before, previews, committed, reimport, after, trace, store.load(7)

    def test_store_swaps_without_changing_the_service_or_memory(self):
        reference = self._workflow(_DictStore())
        with tempfile.TemporaryDirectory() as tmp:
            with closing(SQLiteStore(Path(tmp) / "contract.sqlite", create=True)) as store:
                self.assertEqual(self._workflow(store), reference)
