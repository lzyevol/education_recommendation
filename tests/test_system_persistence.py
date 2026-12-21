"""S1: closed-process version recovery, atomic writes and immutable inputs."""

import json
import random
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from src.system.__main__ import _destination
from src.system.model import FrozenModels, ROOT
from src.system.service import LearningSystem
from src.system.sqlite_store import SQLiteStore


class SystemPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = FrozenModels()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "local.sqlite"

    def cli(self, *args, success=True):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "src.system", "--db", str(self.db), *args],
            cwd=ROOT, encoding="utf-8", capture_output=True)
        self.assertEqual(result.returncode == 0, success, msg=result.stderr)
        return json.loads(result.stdout) if success else result.stderr

    def test_old_versions_exact_in_new_process_including_prior_correction(self):
        # Parent owns the original connection. Each read below uses a brand
        # new interpreter, with no in-memory student object shared between them.
        with closing(SQLiteStore(self.db, create=True)) as store:
            system = LearningSystem(store, self.models)
            system.ingest("synthetic", student_ids=[7])
            old = random.Random(20261215).randrange(1, 299)
            snapshots = {(v, view): system.state(7, version=v, view=view)
                         for v in (old, 300) for view in ("capped", "cumulative")}
            first, last = snapshots[300, "capped"]["recent"][-2:]
            system.correct(first["evidence_ids"][0], "modify", str(1-first["correct"]), "模拟改答")
            for view in ("capped", "cumulative"):
                snapshots[301, view] = system.state(7, view=view)
            system.correct(last["evidence_ids"][0], "revoke", "revoked", "模拟撤销")
            for view in ("capped", "cumulative"):
                snapshots[302, view] = system.state(7, view=view)
            self.assertEqual(store.counts()["versions"], 302)
        for (version, view), snapshot in snapshots.items():
            new = self.cli("state", "--student", "7", "--version", str(version), "--view", view)
            self.assertEqual(snapshot, new)
        self.assertEqual(self.cli("trace", "--student", "7", "--version", "301")["event_id"],
                         first["event_id"])

    def test_additional_event_can_never_overwrite_the_input_or_other_sources(self):
        with closing(SQLiteStore(self.db, create=True)) as store:
            system = LearningSystem(store, self.models)
            system.ingest("synthetic", student_ids=[7])
            before = store.load(7)
            for opts in (dict(source="synthetic", faults=["duplicate"]), dict(source="xes3g5m"),
                         dict(source="synthetic", seed=10)):
                with self.assertRaisesRegex(ValueError, "新库"):
                    system.ingest(student_ids=[7], **opts)
            with patch("src.system.service._digest", return_value="different"):
                with self.assertRaisesRegex(ValueError, "已变化"):
                    system.ingest("synthetic", student_ids=[7])
            self.assertEqual(store.load(7), before)

    def test_failed_second_kc_database_write_rolls_back_every_table(self):
        with closing(SQLiteStore(self.db, create=True)) as store:
            system = LearningSystem(store, self.models)
            system.ingest("xes3g5m", student_ids=[7])
            log = store.load(7)
            self.assertEqual(log.version, 298)
            self.assertEqual(set(log.events[151].knowledge_point_ids), {34, 36})
            store.db.execute("""
                CREATE TEMP TRIGGER fail_last BEFORE INSERT ON deltas
                WHEN NEW.version=299 AND NEW.kc=36
                BEGIN SELECT RAISE(ABORT,'second KC rejected'); END
            """)
            args = ("question_level/train_valid_sequences_quelevel.csv:4720:151:kc:34",
                    "modify", "1", "受控回滚测试")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "second KC"):
                system.correct(*args)
            self.assertEqual(store.counts()["versions"], 298)
            self.assertEqual(store.load(7), log)
        with closing(SQLiteStore(self.db)) as store:
            self.assertEqual(store.load(7), log)
            system = LearningSystem(store, self.models)
            preview = system.correct(*args, preview=True)
            self.assertEqual(system.correct(*args), dict(preview, preview=False))
            self.assertEqual(store.counts()["versions"], 299)
            self.assertEqual(set(system.trace(7, 299)["replay_chains"]), {34, 36})
            # Another evidence ID of the same event has exactly the same effect.
            retry = system.correct(args[0][:-2] + "36", "modify", "1", "重复请求")
            self.assertTrue(retry["repeated"])
            self.assertEqual(retry["revision"]["reason"], args[-1])
            with self.assertRaises(ValueError):
                system.correct(args[0], "revoke", "revoked", "不允许覆盖")
            self.assertEqual(store.load(7).version, 299)

    def test_frozen_cold_m0_and_affected_kcs_include_window_refill(self):
        with closing(SQLiteStore(self.db, create=True)) as store:
            system = LearningSystem(store, self.models)
            system.ingest("xes3g5m", student_ids=[7])
            initial = system.state(7)
            self.assertEqual(initial["model"]["outer_fold"], 1)
            cold = next(s for s in initial["states"] if s["knowledge_point_id"] == 1)
            self.assertEqual(cold["observation_count"], 0)
            self.assertEqual(cold["mastery_probability"], 0.8690846638618706)
            self.assertEqual(system.state(7, version=0)["states"], [])
            args = (initial["recent"][-1]["evidence_ids"][0], "revoke", "revoked", "撤销补位测试")
            preview = system.correct(*args, preview=True)
            self.assertEqual({r["kc_id"] for r in preview["revision"]["changes"]}, {138, 463})
            self.assertEqual(system.state(7), initial)
            result = system.correct(*args, expected_version=298)
            self.assertEqual(result["states"], system.state(7)["states"])
            self.assertEqual(result["states"], preview["states"])
            cumulative = system.state(7, view="cumulative")
            self.assertEqual([r["kc_id"] for r in cumulative["revision"]["changes"]], [138])
            self.assertEqual(system.state(7, version=298), initial)

    def test_stale_version_and_no_action_or_reason_never_write(self):
        info = self.cli("ingest", "--source", "synthetic", "--student", "7")
        self.assertEqual(info["events"], 300)
        recent = self.cli("evidence", "--student", "7", "--limit", "1")["recent"][0]
        args = ("correct", "--evidence", recent["evidence_ids"][0], "--to", "revoked")
        self.cli(*args, "--reason", "测试", success=False)
        self.cli(*args, "--action", "revoke", "--reason", "  ", success=False)
        self.cli(*args, "--action", "modify", "--reason", "测试", success=False)
        self.cli(*args, "--action", "revoke", "--reason", "测试", "--expected-version", "99",
                 success=False)
        self.assertEqual(self.cli("state", "--student", "7")["version"], 300)

    def test_report_is_read_only_and_never_overwrites(self):
        self.cli("ingest", "--source", "synthetic", "--student", "7")
        path = self.db.with_suffix(".md")
        args = ("report", "--student", "7", "--out", str(path))
        self.assertEqual(self.cli(*args)["version"], 300)
        content = path.read_bytes()
        self.assertIn("capped END", content.decode())
        self.cli(*args, success=False)
        self.assertEqual(path.read_bytes(), content)
        for rel in ("data/store.db", "experiments/results/demo/report.md", "research/demo.md"):
            with self.assertRaises(ValueError):
                _destination(ROOT / rel, (".md", ".db"))

    def test_model_files_must_be_complete_and_unchanged(self):
        fake = self.db.parent / "splits/folds.json"
        fake.parent.mkdir()
        fake.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            FrozenModels(self.db.parent)

    def test_rejects_provenance_change_even_if_probability_would_be_unchanged(self):
        with closing(SQLiteStore(self.db, create=True)) as store:
            system = LearningSystem(store, self.models)
            system.ingest("synthetic", student_ids=[7])
            # Deliberate corruption in a disposable fixture, outside the service.
            with store.db:
                store.db.execute("UPDATE events SET question_id=333 WHERE uid=7 AND version=5")
            with self.assertRaisesRegex(ValueError, "原始事件摘要"):
                system.state(7)


if __name__ == "__main__":
    unittest.main()
