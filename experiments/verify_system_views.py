"""S1: check fresh CLI processes against two independent in-memory references."""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.data.learner_memory import LearnerMemory
from src.data.sources import create_source
from src.knowledge.estimator import update
from src.system.model import FrozenModels


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments/results/system"
PLAN = ROOT / "research/phase_0_auditable_memory/06_sample_plan.json"
TOLERANCE = 1e-12


def cli(db, command, *args):
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "src.system", command,
         "--db", str(db), *args], cwd=ROOT, capture_output=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or command)
    return json.loads(result.stdout)


def reference(events, model, view):
    uid = events[0].student_id
    if view == "cumulative":
        memory = LearnerMemory(uid, initial_mastery_by_kc=model.priors)
        for event in events:
            memory.process_event(event, model.params)
        return memory.knowledge_states

    # END has no target key. Preserve every observed KC, including ones whose
    # entire history fell outside the last 199 positions.
    kcs = {kc for event in events for kc in event.knowledge_point_ids}
    states = {kc: KnowledgeState(uid, kc, model.priors.get(kc, model.params.initial_mastery))
              for kc in kcs}
    if len(events) >= 200:
        for event in events[-199:]:
            for obs in KCObservation.from_learning_event(event):
                kc = obs.knowledge_point_id
                states[kc] = update(obs, states[kc], model.params).state
    return states


def check(field, actual, expected, **context):
    if type(actual) is not type(expected) or actual != expected:
        raise AssertionError(dict(context, field=field, expected=expected, actual=actual))


def verify_source(db, source, ids, models, summary):
    grouped = {uid: [] for uid in ids}
    for event in create_source(source).iter_events(student_ids=set(ids)):
        grouped[event.student_id].append(event)
    check("observed_students", sorted(uid for uid in ids if grouped[uid]), ids)
    expected = sum(map(len, grouped.values()))
    args = ["--source", source]
    if source == "xes3g5m":
        args.extend(["--student", *map(str, ids)])
    summary.update(student_ids=ids, ingests=[], idempotent=False, checked_kcs=0,
                   max_abs_difference={"cumulative": 0.0, "capped": 0.0})
    for run in (1, 2):
        data = cli(db, "ingest", *args)
        counts = {key: data[key] for key in ("students", "events", "versions")}
        summary["ingests"].append(counts)
        check("counts", counts, dict(students=len(ids), events=expected, versions=expected),
              ingest=run)
    summary.update(counts, idempotent=True)

    for uid, events in grouped.items():
        model = models.student(source, uid)
        for view in ("cumulative", "capped"):
            target = reference(events, model, view)
            data = cli(db, "state", "--student", str(uid), "--view", view)
            context = dict(student_id=uid, version=len(events), view=view)
            for field, value in context.items():
                check(field, data[field], value, **context)
            actual = {row["knowledge_point_id"]: row for row in data["states"]}
            check("unique_kcs", len(actual), len(data["states"]), **context)
            check("kc_ids", sorted(actual), sorted(target), **context)
            maxima = summary["max_abs_difference"]
            for kc in sorted(target):
                for key, expected_value in asdict(target[kc]).items():
                    value = actual[kc][key]
                    if key != "mastery_probability":
                        check(key, value, expected_value, kc=kc, **context)
                        continue
                    delta = abs(value - expected_value)
                    maxima[view] = max(maxima[view], delta)
                    if not math.isfinite(delta) or delta > TOLERANCE:
                        raise AssertionError(dict(context, kc=kc, field=key, expected=expected_value,
                                                  actual=value, abs_difference=delta))
            if view == "cumulative":
                summary["checked_kcs"] += len(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    path = parser.parse_args().out.resolve()
    if not path.is_relative_to(OUTPUT) or path.suffix != ".json" or path.exists():
        parser.error("--out must be a new .json file under experiments/results/system")
    path.parent.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    development = sorted({r["student_id"] for r in plan["selected_students"]} | {7})
    models = FrozenModels()
    report = dict(tolerance=TOLERANCE, sources={}, first_difference=None, passed=False)
    try:
        with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
            for source, ids in (("xes3g5m", development), ("synthetic", list(range(1, 11)))):
                print(f"Checking {source}: {len(ids)} students", file=sys.stderr, flush=True)
                summary = report["sources"][source] = {}
                verify_source(Path(tmp) / f"{source}.sqlite", source, ids, models, summary)
        report["passed"] = True
    except AssertionError as exc:
        report["first_difference"] = dict(source=source, **exc.args[0])
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
        report["error"] = str(exc)
    with path.open("x", encoding="utf-8") as dest:
        json.dump(report, dest, indent=2, ensure_ascii=False)
        dest.write("\n")
    print(json.dumps(report, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
