"""Run regressions without opening the sealed test dataset.

Run ordinary tests with their original inputs. Run four sealed-data cases in a
separate suite using generated CSVs, with their original assertions intact.
These synthetic checks do not re-evaluate the sealed data.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = PROJECT_ROOT / "experiments" / "results" / "demo"
SUBSTITUTED_TESTS = (
    "tests.test_baseline.BaselineTests.test_fast_window_scorer_matches_reference_on_real_rows",
    "tests.test_baseline.BaselineTests.test_real_question_window_331_ambiguous_history_is_excluded",
    "tests.test_evidence.EvidenceTests.test_sealed_test_baseline_matches_existing_scorer",
    "tests.test_evidence.EvidenceTests.test_lightweight_test_rule_matches_memory_path",
)


class _FileBoundary:
    """Audit hook active only while this runner discovers and executes tests."""

    def __init__(self, *, protect_demo: bool = False) -> None:
        self.active = True
        self.protect_demo = protect_demo
        self.blocked: list[dict[str, str]] = []
        self.data_root = (PROJECT_ROOT / "data").resolve()
        self.results_root = (PROJECT_ROOT / "experiments" / "results").resolve()
        self.research_root = (PROJECT_ROOT / "research").resolve()
        self.demo_root = DEMO_ROOT.resolve()

    def _check(self, raw_path, *, writing: bool, operation: str) -> None:
        if not isinstance(raw_path, (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(raw_path)).resolve()
        # Legacy path initialization calls mkdir(exist_ok=True).  An already
        # existing directory cannot be created or changed by this operation.
        if operation == "os.mkdir" and path.is_dir():
            return
        protected_data = path.is_relative_to(self.data_root)
        sealed = protected_data and any(
            part.lower().startswith(("test", "events_test", "observations_test"))
            for part in path.relative_to(self.data_root).parts)
        frozen_output = (path.is_relative_to(self.research_root) or
                         (path.is_relative_to(self.results_root) and
                          (self.protect_demo or not path.is_relative_to(self.demo_root))))
        protocol = path.parent == PROJECT_ROOT and path.match("PROTOCOL*.md")
        if sealed or (writing and (protected_data or frozen_output or protocol)):
            self.blocked.append({"operation": operation, "path": str(path)})
            name = "System" if self.protect_demo else "WO-A"
            raise PermissionError(f"{name} verification forbids {operation}: {path}")

    def __call__(self, event: str, args: tuple) -> None:
        if not self.active:
            return
        if event == "open":
            mode = args[1] if len(args) > 1 else "r"
            flags = args[2] if len(args) > 2 else 0
            writing = (isinstance(mode, str) and any(char in mode for char in "wax+")) or (
                isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT |
                                                        os.O_TRUNC | os.O_APPEND)))
            self._check(args[0], writing=writing, operation="write" if writing else "read")
        elif event == "sqlite3.connect" and self.protect_demo:
            # Native SQLite opens bypass Python's regular open audit event.
            database = os.fsdecode(args[0])
            if database.startswith("file:"):
                from urllib.request import url2pathname
                database = url2pathname(database[5:].split("?", 1)[0])
            if database not in ("", ":memory:"):
                self._check(database, writing=True, operation=event)
        elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.truncate", "os.utime"):
            self._check(args[0], writing=True, operation=event)
        elif event in ("os.rename", "os.link", "os.symlink"):
            for raw_path in args[:2]:
                self._check(raw_path, writing=True, operation=event)


def _write_fixture(root: Path) -> tuple[Path, Path]:
    """Generate independent windows, including the legacy row/position shape."""
    question_path = root / "question_level" / "test_window_sequences_quelevel.csv"
    kc_path = root / "kc_level" / "test_question_window_sequences.csv"
    question_path.parent.mkdir(parents=True)
    kc_path.parent.mkdir(parents=True)
    common = ("fold", "uid", "questions", "concepts", "responses", "timestamps", "selectmasks")
    with question_path.open("w", encoding="utf-8", newline="") as question_file, \
            kc_path.open("w", encoding="utf-8", newline="") as kc_file:
        question_writer = csv.DictWriter(question_file, fieldnames=common)
        kc_writer = csv.DictWriter(kc_file, fieldnames=(*common, "is_repeat", "qidxs"))
        question_writer.writeheader()
        kc_writer.writeheader()
        for row in range(332):
            if row == 331:
                # An artificial same-key history/target pair at the positions
                # asserted by the old test.  It contains no actual dataset row.
                questions = [372] + [-1] * 198 + [372]
                concepts = [5] + [-1] * 198 + [5]
                responses = [1] + [-1] * 198 + [0]
                timestamps = [1000] + [-1] * 198 + [1000]
                masks = [0] + [-1] * 198 + [1]
                indices = [0] + [-1] * 198 + [0]
            else:
                questions = [100 + row * 10 + position for position in range(6)]
                concepts = [5] * 6
                responses = [1, 1, 0, 0, 1, row % 2]
                timestamps = [1000 + position for position in range(6)]
                masks = [0, 0, 0, 0, 1, 1]
                indices = list(range(6))
            columns = (questions, concepts, responses, timestamps, masks)
            values = {name: ",".join(map(str, column))
                      for name, column in zip(common[2:], columns, strict=True)}
            record = {"fold": -1, "uid": row + 7, **values}
            question_writer.writerow(record)
            kc_writer.writerow({**record,
                                "is_repeat": ",".join("-1" if q == -1 else "0" for q in questions),
                                "qidxs": ",".join(map(str, indices))})
    return question_path, kc_path


def _cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _cases(item)
        else:
            yield item


def _run_suite(suite, label, log):
    log.write(f"\n=== {label} ===\n")
    with redirect_stdout(log), redirect_stderr(log):
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    return {
        "tests_run": result.testsRun,
        "skipped": len(result.skipped),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "success": result.wasSuccessful(),
    }


def run_verification(out: Path | None = None) -> dict:
    out = Path(out or DEMO_ROOT / "tests.json").resolve()
    if not out.is_relative_to(DEMO_ROOT.resolve()) or out.suffix.lower() != ".json":
        raise ValueError("verification output must be a JSON file under experiments/results/demo")
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log")
    if not log_path.resolve().is_relative_to(DEMO_ROOT.resolve()):
        raise ValueError("verification log must stay under experiments/results/demo")
    report, log = _run_verified_suites(log_path)
    log_path.write_text(log, encoding="utf-8")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _run_verified_suites(log_path: Path, *, protect_demo: bool = False) -> tuple[dict, str]:
    """Run the shared isolation checks without publishing any result files."""
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    boundary = _FileBoundary(protect_demo=protect_demo)
    sys.addaudithook(boundary)
    log = io.StringIO()
    try:
        # Discover once before applying any temporary paths. In particular,
        # source IDs in development inputs must remain relative to their real root.
        suite = unittest.TestLoader().discover(
            str(PROJECT_ROOT / "tests"), pattern="test*.py", top_level_dir=str(PROJECT_ROOT))
        discovered = suite.countTestCases()
        ordinary, synthetic = unittest.TestSuite(), unittest.TestSuite()
        for case in _cases(suite):
            target = synthetic if case.id() in SUBSTITUTED_TESTS else ordinary
            target.addTest(case)
        if sorted(case.id() for case in synthetic) != sorted(SUBSTITUTED_TESTS):
            raise RuntimeError("sealed-data regression list differs from discovered tests")
        original_result = _run_suite(ordinary, "Original inputs, no substitutions", log)
        with tempfile.TemporaryDirectory(prefix="wo_a_fixture_") as directory, ExitStack() as stack:
            root = Path(directory)
            question_path, kc_path = _write_fixture(root)
            for module_name, changes in (
                    ("src.data.xes_loader", {"DATASET_ROOT": root}),
                    ("experiments.window_scorer", {"DATASET_ROOT": root}),
                    ("experiments.baselines", {"TEST_WINDOW_FILE": question_path,
                                               "KC_TEST_WINDOW_FILE": kc_path}),
                    ("experiments.evidence_study", {"TEST_WINDOW": question_path}),
                    ("experiments.evidence_test", {"TEST_WINDOW": question_path}),
                    ("tests.test_baseline", {"TEST_WINDOW_FILE": question_path,
                                            "KC_TEST_WINDOW_FILE": kc_path}),
                    ("tests.test_evidence", {"TEST_WINDOW": question_path})):
                module = importlib.import_module(module_name)
                for name, value in changes.items():
                    stack.enter_context(patch.object(module, name, value))
            synthetic_result = _run_suite(
                synthetic, "Synthetic rechecks only, generated CSVs replace sealed inputs", log)
        totals = {key: original_result[key] + synthetic_result[key]
                  for key in ("tests_run", "skipped", "failures", "errors")}
        report = {
            "scope": "original-input regressions and separate synthetic rechecks",
            "discovered": discovered,
            **totals,
            "original_inputs": original_result,
            "synthetic_rechecks": synthetic_result,
            "success": (original_result["success"] and synthetic_result["success"]
                        and totals["tests_run"] == discovered and not boundary.blocked),
            "substituted_fixture_tests": list(SUBSTITUTED_TESTS),
            "sealed_test_dataset_opened": False,
            "blocked_io_attempts": boundary.blocked,
            "log": str(log_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "limitation": "The four substituted cases verify generated inputs; this run does not revalidate sealed real-data rows.",
        }
        return report, log.getvalue()
    finally:
        boundary.active = False
        sys.dont_write_bytecode = previous_bytecode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEMO_ROOT / "tests.json")
    args = parser.parse_args()
    report = run_verification(args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["success"] else 1)


if __name__ == "__main__":
    main()
