"""WO-A gate A3: twenty reproducible source/event repair checks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from experiments.feasibility.evaluate_repair_cost import EXPECTED_PLAN_SHA256, PLAN
from experiments.feasibility.repair import (
    build_memory, correction_for, parameters, replay_events, run_repair,
)
from experiments.feasibility.revision_baselines import Revision, replay_revision
from src.data.kc_observation import KCObservation
from src.data.sources import create_source
from src.data.sources.synthetic import FAULTS
from src.memory.trace import trace_evidence_chain, trace_event_version
from src.memory.updater import correct_event


SEED = 20261214


def independent_count(events, revision, params):
    """B1 replay with target-ID alignment, without the repair counter helper."""
    reference = replay_revision(replay_events(events), student_id=events[0].student_id,
                                params=params, revision=revision)
    old = {target.event_id: target for target in
           (*reference.before.targets, reference.before.terminal)}
    affected_states = total_states = 0
    for target in (*reference.after.targets, reference.after.terminal):
        before = old[target.event_id]
        for previous, current in zip(before.mastery, target.mastery):
            total_states += 1
            if abs(current - previous) > 1e-9:
                affected_states += 1
    return affected_states, total_states


def check_trace(events, revision, params):
    """Exercise the public trace against a real atomic event correction."""
    memory = build_memory(events, params)
    previous = memory.get_history()
    version = memory.memory_version
    record = correct_event(memory, revision.event_id, correction_for(revision), params)
    if memory.memory_version != version + 1 or record.version != version + 1:
        raise AssertionError("one request must publish exactly one version")
    if memory.get_history()[:-1] != previous:
        raise AssertionError("original history was modified")
    target = next(event for event in events if event.event_id == revision.event_id)
    committed = trace_event_version(memory, version + 1)
    if committed is not record or set(committed.replay_chains) != set(target.knowledge_point_ids):
        raise AssertionError("version lookup did not recover all corrected KCs")
    evidence_ids = []
    for observation in KCObservation.from_learning_event(target):
        original, chain = trace_evidence_chain(memory, observation.evidence_id)
        if original is None or original.record.event != target or len(chain) != 1:
            raise AssertionError("missing or ambiguous original/correction evidence chain")
        child = chain[0]
        if child.version != record.version or child.correction != record.correction:
            raise AssertionError("KC chain did not join the atomic event version")
        if child.target_knowledge_point_id != observation.knowledge_point_id:
            raise AssertionError("KC chain points to the wrong state")
        entries = committed.replay_chains[observation.knowledge_point_id]
        if entries != child.replay or entries[0].evidence_id != observation.evidence_id:
            raise AssertionError("version lookup and evidence lookup disagree")
        evidence_ids.append(observation.evidence_id)
    return record.version, evidence_ids


def validate_group(source_name, events, event, kind):
    revision = Revision(kind, event.event_id, 1 - event.correct if kind == "modify" else None)
    params = parameters(source_name, event.student_id)
    result = run_repair(events, revision, params)
    independent = independent_count(events, revision, params)
    actual = result["affected_states"], result["total_states"]
    if actual != independent:
        raise AssertionError(f"independent impact mismatch: {actual} != {independent}")
    version, evidence_ids = check_trace(events, revision, params)
    if version != result["version"]:
        raise AssertionError("repair result returned a different event version")
    if not result["consistency_pass"] or result["max_abs_difference"] > 1e-12:
        raise AssertionError("A3 consistency gate failed")
    return {
        "source": source_name, "student_id": event.student_id,
        "event_id": event.event_id, "evidence_ids": evidence_ids, "kind": kind,
        "version": version, "version_increment": 1,
        "all_kc_trace_pass": True, "version_lookup_pass": True,
        "max_abs_difference": result["max_abs_difference"],
        "consistency_pass": result["consistency_pass"],
        "affected_states": actual[0], "total_states": actual[1],
        "independent_affected_states": independent[0],
        "independent_total_states": independent[1],
        "independent_count_pass": True,
        "timing_repeats": result["timing_repeats"],
    }


def validate():
    plan_bytes = PLAN.read_bytes()
    if sha256(plan_bytes).hexdigest() != EXPECTED_PLAN_SHA256:
        raise ValueError("frozen Phase 0 sample plan hash does not match")
    selected = json.loads(plan_bytes)["selected_students"]
    real_students = {row["student_id"] for row in selected}
    grouped = {}
    for source_name, student_ids in (("xes3g5m", real_students),
                                     ("synthetic", set(range(1, 11)))):
        source = create_source(source_name, **({"faults": FAULTS}
                                              if source_name == "synthetic" else {}))
        by_student = defaultdict(list)
        for event in source.iter_events(student_ids=student_ids, folds={0, 1, 2, 3}):
            by_student[event.student_id].append(event)
        if set(by_student) != student_ids:
            raise AssertionError("a requested development student is missing")
        grouped[source_name] = {uid: tuple(events) for uid, events in by_student.items()}
    rng = random.Random(SEED)
    rows = []
    for source_name, by_student in grouped.items():
        # Without replacement: ten independent students per source; the event
        # position is sampled within each student's entire physical history.
        students = rng.sample(sorted(by_student), 10)
        for index, uid in enumerate(students):
            events = by_student[uid]
            event = rng.choice(events)
            rows.append(validate_group(source_name, events, event,
                                       "modify" if index % 2 == 0 else "revoke"))
    return {
        "gate": "A3", "seed": SEED, "group_count": len(rows),
        "groups_per_source": {"xes3g5m": 10, "synthetic": 10},
        "source_folds": [0, 1, 2, 3],
        "sample_plan_sha256": EXPECTED_PLAN_SHA256,
        "max_abs_difference": max(row["max_abs_difference"] for row in rows),
        "independent_count_pass": all(row["independent_count_pass"] for row in rows),
        "all_kc_trace_pass": all(row["all_kc_trace_pass"] for row in rows),
        "version_lookup_pass": all(row["version_lookup_pass"] for row in rows),
        "all_versions_increment_once": all(row["version_increment"] == 1 for row in rows),
        "pass": all(row["consistency_pass"] for row in rows),
        "synthetic_faults": list(FAULTS),
        "synthetic_injected_only": True,
        "fault_note": "四类合成故障仅用于演示与自检，不代表真实平台的错误率。",
        "timing_note": "这20组只作一致性验收；能力耗时必须取冻结108次修订负载。",
        "rows": rows,
    }


def write_validation(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists; choose a new output path")
    result = validate()
    write_validation(args.out, result)
    print(json.dumps({key: result[key] for key in (
        "group_count", "max_abs_difference", "independent_count_pass",
        "all_kc_trace_pass", "all_versions_increment_once", "pass",
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
