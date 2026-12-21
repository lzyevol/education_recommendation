"""Checks of the isolation policy, with no actual discovery or dataset opens."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import verify_system
from experiments.feasibility.verify_demo import PROJECT_ROOT, _FileBoundary


class SystemGuardTests(unittest.TestCase):
    def test_system_protects_demo_other_results_research_and_protocols(self):
        boundary = _FileBoundary(protect_demo=True)
        for path in (
            "experiments/results/demo/example.json",
            "experiments/results/priors/example.csv",
            "experiments/results/system/old.sqlite",
            "research/guard-example.md",
            "PROTOCOL_GUARD.md",
            "data/raw/guard-example.csv",
        ):
            # Call the hook with simulated audit events. No file is opened.
            filename = PROJECT_ROOT / path
            with self.subTest(path=path):
                boundary("open", (filename, "r", 0))
                with self.assertRaises(PermissionError):
                    boundary("open", (filename, "w", 0))
                with self.assertRaises(PermissionError):
                    boundary("os.remove", (filename,))
        self.assertEqual(len(boundary.blocked), 12)
        _FileBoundary()("open", (PROJECT_ROOT / "experiments/results/demo/example.json", "w", 0))

    def test_sealed_reads_and_native_sqlite_writes_are_blocked(self):
        boundary = _FileBoundary(protect_demo=True)
        for filename in ("test_guard.csv", "events_test_guard.jsonl", "observations_test_guard.jsonl"):
            with self.assertRaises(PermissionError):
                boundary("open", (PROJECT_ROOT / "data" / filename, "r", 0))
        frozen = PROJECT_ROOT / "experiments/results/demo/guard-example.sqlite"
        for database in (str(frozen), frozen.as_uri() + "?mode=rw"):
            with self.assertRaises(PermissionError):
                boundary("sqlite3.connect", (database,))
        with tempfile.TemporaryDirectory() as tmp:
            boundary("sqlite3.connect", (Path(tmp) / "events.sqlite",))
            boundary("sqlite3.connect", (":memory:",))
            boundary("open", (Path(tmp) / "test_guard.csv", "r", 0))
        self.assertEqual(len(boundary.blocked), 5)

    def test_only_new_system_pairs_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            verify_system, "SYSTEM_ROOT", Path(tmp).resolve() / "system"
        ), patch.object(verify_system, "_run_verified_suites") as run:
            root = verify_system.SYSTEM_ROOT
            for name in ("../demo/guard.json", "outside/../../report.json", "summary.csv"):
                with self.assertRaises(ValueError):
                    verify_system.run_verification(root / name)
            root.mkdir()
            for suffix in (".json", ".log"):
                existing = root / ("result" + suffix)
                existing.write_text("unchanged", encoding="utf-8")
                with self.assertRaises(FileExistsError):
                    verify_system.run_verification(root / "result.json")
                self.assertEqual(existing.read_text(encoding="utf-8"), "unchanged")
                existing.unlink()
            run.assert_not_called()

            run.return_value = ({"success": True}, "isolated\n")
            out = root / "run-1" / "results.json"
            verify_system.run_verification(out)
            run.assert_called_once_with(out.with_suffix(".log"), protect_demo=True)
            self.assertTrue(json.loads(out.read_text(encoding="utf-8"))["success"])
            self.assertEqual(out.with_suffix(".log").read_text(encoding="utf-8"), "isolated\n")
            with self.assertRaises(FileExistsError):
                verify_system.run_verification(out)
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
