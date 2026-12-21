"""S1: commit in one process, verify all old versions in a second process."""

import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from src.data.learner_memory import LearnerMemory
from src.data.sources import create_source
from src.memory.updater import EvidenceCorrection, correct_event
from src.system.model import ROOT, SYSTEM
from src.system.report import render_report
from src.system.service import LearningSystem
from src.system.sqlite_store import SQLiteStore


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _signature(states):
    # Canonical, round-trip precision. Compare the entire state including IDs.
    values = [asdict(states[k]) for k in sorted(states)]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def version_digests(log):
    return [_signature(log.state_at(v)) for v in range(log.version + 1)]


def reopened(db, uid):
    with closing(SQLiteStore(db)) as store:
        system = LearningSystem(store)
        log = store.load(uid)
        # state() independently reconstructs events and revisions up to this
        # version, checking every persisted delta against the public methods.
        current = {view: system.state(uid, view=view) for view in ("capped", "cumulative")}
        return dict(signatures=version_digests(log), current=current)


def fresh_process(db, uid):
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "experiments.verify_system_versions",
         "--read-db", str(db), "--student", str(uid)],
        cwd=ROOT, capture_output=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    db = output / "student_7.sqlite"
    source, uid = "xes3g5m", 7
    adapter = create_source(source)
    events = tuple(adapter.iter_events(student_ids={uid}))
    names = adapter.kc_names()
    report = dict(source=source, student=uid, steps=[])
    with closing(SQLiteStore(db, create=True)) as store:
        service = LearningSystem(store)
        model = service.models.student(source, uid)
        reference = LearnerMemory(uid, initial_mastery_by_kc=model.priors)
        for e in events:
            reference.process_event(e, model.params)
        service.ingest(source, student_ids=[uid])
        original = version_digests(store.load(uid))
        for i, (position, kc, action, value) in enumerate(
                ((151, 34, "modify", "1"), (297, 138, "revoke", "revoked")), 1):
            event = events[position]
            eid = f"{event.source_file}:{event.source_row}:{event.position}:kc:{kc}"
            reason = "受控回归示例，仅验证版本和状态，不判定原始作答有错"
            args = (eid, action, value, reason)
            preview = {view: service.correct(*args, preview=True, view=view)
                       for view in ("capped", "cumulative")}
            old = reference.memory_version
            _require(store.load(uid).version == old, "preview wrote a version")
            applied = service.correct(*args, expected_version=old)
            _require(applied["version"] == old + 1, "correction did not commit exactly once")
            correction = (EvidenceCorrection("answer", int(value), reason) if action == "modify"
                          else EvidenceCorrection("duplicate", reason=reason))
            correct_event(reference, event.event_id, correction, model.params)
            for view, before in preview.items():
                actual = service.state(uid, view=view)
                for key in ("states", "model", "revision", "version", "view"):
                    _require(before[key] == actual[key], f"preview differs for {view}/{key}")
                path = output / f"v{old + 1}_{view}.md"
                with path.open("x", encoding="utf-8", newline="") as dest:
                    dest.write(render_report(actual, names))
            trace = service.trace(uid, old + 1)
            _require(set(trace["replay_chains"]) == set(event.knowledge_point_ids), "incomplete chain")
            log = store.load(uid)
            latest = version_digests(log)
            _require(latest[:-1] == original, "old version changed after correction")
            original = latest
            report["steps"].append(dict(action=action, evidence_id=eid, version=old + 1,
                                        kcs=list(event.knowledge_point_ids), preview_matches=True))
        # Check each historical version against the reference state_at, including
        # KCs that had not yet been encountered at that version.
        checked = 0
        maximum = 0.0
        for v in range(log.version + 1):
            actual = log.state_at(v)
            for kc in reference.knowledge_states:
                expected = reference.state_at(v, kc)
                observed = actual.get(kc)
                if expected is not None and observed is not None:
                    maximum = max(maximum, abs(expected.mastery_probability - observed.mastery_probability))
                _require(expected == observed, f"student={uid} version={v} kc={kc} "
                         f"expected={expected} actual={observed}")
                checked += 1
        current = {view: service.state(uid, view=view) for view in ("capped", "cumulative")}
        report.update(versions=log.version, state_at_queries=checked, max_abs_difference=maximum,
                      version_ids_including_zero=len(original), original_events=len(events))
    after = fresh_process(db, uid)
    _require(after["signatures"] == original, "historical states changed on reopen")
    _require(after["current"] == current, "current state changed on reopen")
    with closing(SQLiteStore(db)) as store:
        service = LearningSystem(store)
        for _ in range(5):
            repeated = service.correct(*args)
            _require(repeated["repeated"] and repeated["version"] == log.version, "retry changed version")
        counts = service.ingest(source, student_ids=[uid])
        _require(counts["inserted"] == 0 and counts["versions"] == log.version, "re-ingest changed counts")
        _require(version_digests(store.load(uid)) == original, "re-ingest changed historical states")
    report.update(retries=5, reingested=counts, restart_exact=True, old_versions_unchanged=True,
                  all_fields_exact=True, passed=True)
    with (output / "verification.json").open("x", encoding="utf-8") as dest:
        json.dump(report, dest, indent=2, ensure_ascii=False)
        dest.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--out", type=Path)
    inputs.add_argument("--read-db", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--student", type=int, default=7, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.read_db:
        path = args.read_db.resolve()
        if not path.is_relative_to(SYSTEM) or path.suffix != ".sqlite":
            parser.error("expected system database")
        print(json.dumps(reopened(path, args.student)))
    else:
        path = args.out.resolve()
        if not path.is_relative_to(SYSTEM) or path == SYSTEM or path.exists():
            parser.error("choose a new directory under experiments/results/system")
        print(json.dumps(run(path)))


if __name__ == "__main__":
    main()
