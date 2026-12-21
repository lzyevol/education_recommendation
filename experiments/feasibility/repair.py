"""Event-level repair, with the frozen Phase 0 capped state projection."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from dataclasses import asdict, replace
from time import perf_counter_ns

from experiments.feasibility.evaluate_repair_cost import affected, compare, quantile
from experiments.feasibility.repair_baselines import prepare, repair as repair_projection
from experiments.feasibility.revision_baselines import (
    ReplayEvent, Revision, load_frozen_parameters,
)
from src.data.kc_observation import KCObservation
from src.data.learner_memory import LearnerMemory
from src.data.knowledge_state import KnowledgeState
from src.data.sources import create_source
from src.knowledge.estimator import BKTParameters
from src.memory import updater
from src.memory.trace import trace_event_version


REPEATS = 5


def parameters(source_name, student_id):
    if source_name == "synthetic":
        return BKTParameters(0.30, 0.05, 0.20, 0.15)
    assignments, rows = load_frozen_parameters()
    if student_id not in assignments:
        raise ValueError("student is not in the frozen development split")
    return rows[assignments[student_id]]


def load_events(source_name, student_id, *, faults=()):
    options = {"faults": tuple(faults)} if source_name == "synthetic" else {}
    if faults and source_name != "synthetic":
        raise ValueError("fault injection is restricted to the synthetic source")
    source = create_source(source_name, **options)
    events = tuple(source.iter_events(student_ids={student_id}, folds={0, 1, 2, 3}))
    if not events:
        raise ValueError(f"no events for student {student_id} in development folds 0-3. "
                         "Try --student 7, which is available in both sources.")
    return source, events


def evidence_rows(events, limit=10):
    """Return complete copyable IDs, with no parsing assumptions about a source."""
    if limit < 1:
        raise ValueError("evidence limit must be positive")
    return [{"event_id": event.event_id, "correct": event.correct,
             "source_file": event.source_file, "source_row": event.source_row,
             "window_index": event.window_index, "position": event.position,
             "evidence_ids": [o.evidence_id for o in KCObservation.from_learning_event(event)]}
            for event in events[-limit:]]


def parse_revision(text, events):
    kind, separator, remainder = text.partition(":")
    if not separator or kind not in ("modify", "revoke"):
        raise ValueError("use modify:<event_or_evidence_id>:0|1 or revoke:<id>")
    value = None
    if kind == "modify":
        identifier, separator, answer = remainder.rpartition(":")
        if not separator or answer not in ("0", "1"):
            raise ValueError("modify requires a final :0 or :1")
        value = int(answer)
    else:
        identifier = remainder
    matches = [event for event in events if identifier == event.event_id or any(
        identifier == o.evidence_id for o in KCObservation.from_learning_event(event))]
    if len(matches) != 1:
        raise ValueError("ID must identify exactly one event; use --list-evidence 10")
    event = matches[0]
    if kind == "modify" and event.correct == value:
        raise ValueError("modify must change the recorded answer")
    return Revision(kind, event.event_id, value)


def default_revision(events):
    # Prefer a multi-KC example near the midpoint, independent of outcomes.
    middle = len(events) // 2
    index = min((i for i, e in enumerate(events) if len(e.knowledge_point_ids) > 1),
                key=lambda i: abs(i - middle), default=middle)
    event = events[index]
    return Revision("modify", event.event_id, 1 - event.correct)


def build_memory(events, params):
    memory = LearnerMemory(events[0].student_id)
    for event in events:
        memory.process_event(event, params)
    return memory


def replay_events(events):
    return tuple(ReplayEvent(e.event_id, e.student_id, e.question_id,
                            e.knowledge_point_ids, e.correct, e.timestamp_ms,
                            i, e.source_file, e.source_row, e.position)
                 for i, e in enumerate(events))


def correction_for(revision):
    return updater.EvidenceCorrection(
        "answer" if revision.kind == "modify" else "duplicate",
        revision.new_correct, "explicit event-level demo request; not an error diagnosis")


def independent_impact(before, after):
    """Align stable state keys independently of the production impact counter."""
    original = {key: value for key, value, _ in before.iter_states()}
    changed = total = 0
    for key, value, _ in after.iter_states():
        changed += abs(value - original[key]) > 1e-9
        total += 1
    return changed, total


def independent_memory_check(events, revision, params, memory):
    revised = tuple(replace(e, correct=revision.new_correct)
                    if e.event_id == revision.event_id and revision.kind == "modify" else e
                    for e in events
                    if not (e.event_id == revision.event_id and revision.kind == "revoke"))
    clean = LearnerMemory(memory.student_id)
    for event in revised:
        clean.process_event(event, params)
    maximum = 0.0
    for kc in {kc for event in events for kc in event.knowledge_point_ids}:
        prior = KnowledgeState(memory.student_id, kc, params.initial_mastery)
        actual = memory.get_state(kc) or prior
        expected = clean.get_state(kc) or prior
        maximum = max(maximum, abs(actual.mastery_probability - expected.mastery_probability))
        if replace(actual, mastery_probability=expected.mastery_probability) != expected:
            raise AssertionError("event correction metadata differs from independent replay")
    return maximum


def run_repair(events, revision, params):
    """One atomic event revision and its capped materialized view; no source writes.

    Copies and cache construction are outside timing. The existing B4 projection
    is computed before publishing the event version on the isolated trial memory.
    A projection or KC failure therefore publishes no partially repaired result.
    """
    original = build_memory(events, params)
    stream = replay_events(events)
    prepared = prepare(stream, student_id=original.student_id, params=params, mode="B4")
    reference = repair_projection(prepare(stream, student_id=original.student_id,
                                         params=params, mode="B1"), revision)
    samples, projection_samples, version_samples = [], [], []
    record = memory = result = None
    for trial in range(REPEATS + 1):
        memory = deepcopy(original)
        start = perf_counter_ns()
        result = repair_projection(prepared, revision)
        projected = perf_counter_ns()
        record = updater.correct_event(memory, revision.event_id, correction_for(revision), params)
        end = perf_counter_ns()
        if trial:
            samples.append((end - start) / 1e6)
            projection_samples.append((projected - start) / 1e6)
            version_samples.append((end - projected) / 1e6)
    _, maximum, _ = compare(reference, result, "all")
    maximum = max(maximum, independent_memory_check(events, revision, params, memory))
    counts = affected(prepared.before, result.after, revision.event_id)
    independent = independent_impact(prepared.before, reference.after)
    if independent != (counts["affected_all"], counts["N_all"]):
        raise AssertionError("independent affected-state count disagrees")
    if memory.memory_version != original.memory_version + 1:
        raise AssertionError("event revision must publish exactly one version")
    if trace_event_version(memory, memory.memory_version) is not record:
        raise AssertionError("committed version does not identify the returned correction")
    by_event = {event.event_id: event for event in events}
    current, preview = [], []
    affected_kcs = Counter()
    examples = {}
    old_cells = {key: value for key, value, _ in prepared.before.iter_states()}
    for key, value, _ in result.after.iter_states():
        if abs(old_cells[key] - value) > 1e-9:
            kc, position = key[1:]
            affected_kcs[kc] += 1
            if kc not in examples:
                examples[kc] = {"target_position": position, "before": old_cells[key], "after": value}
    if sum(affected_kcs.values()) != counts["affected_all"]:
        raise AssertionError("per-KC impact does not sum to the affected state count")
    for col, kc in enumerate(prepared.before.kcs):
        provenance = prepared.before.provenance(prepared.before.terminal.event_id, kc)
        last = None
        if provenance:
            last = next(o.evidence_id for o in KCObservation.from_learning_event(
                by_event[provenance[-1].event_id]) if o.knowledge_point_id == kc)
        before = prepared.before.terminal.mastery[col]
        after = result.after.terminal.mastery[col]
        current.append({"kc": kc, "mastery": before,
                        "observation_count": prepared.before.terminal.history_counts[col],
                        "last_evidence_id": last})
        preview.append({"kc": kc, "before": before, "after": after,
                        "affected_in_state_domain": kc in affected_kcs,
                        "changed_cells": affected_kcs[kc], "first_change": examples.get(kc),
                        "end_changed": abs(before - after) > 1e-9})
    return {
        "scope": "event revision; capped surviving historical targets x all observed KCs + END",
        "revision": asdict(revision), "version": record.version,
        "original_answer": by_event[revision.event_id].correct,
        "previous_version": original.memory_version,
        "affected_states": counts["affected_all"], "total_states": counts["N_all"],
        "affected_ratio": counts["affected_all_ratio"],
        "independent_affected_states": independent[0], "independent_total_states": independent[1],
        "max_abs_difference": maximum, "consistency_pass": maximum <= 1e-12,
        "repair_ms_median": quantile(samples, .5), "repair_ms_p95": quantile(samples, .95),
        "repair_ms_samples": samples, "b4_projection_ms_samples": projection_samples,
        "event_version_ms_samples": version_samples, "timing_repeats": REPEATS,
        "timing_scope": "B4 capped projection + atomic event version and per-KC evidence chains; warmup excluded",
        "b1_replay_ops": reference.cost.replayed_events,
        "b4_replay_ops": result.cost.replayed_events,
        "current_states": current, "impact_preview": preview,
        "correction_chain": asdict(record),
        "note": "Evidence IDs are accepted as aliases of the containing event; every KC of that event is revised. Single-request timing is diagnostic, not the capability number.",
    }


def add_source_arguments(parser):
    parser.add_argument("--source", choices=("xes3g5m", "synthetic"), required=True)
    parser.add_argument("--student", type=int, default=7)
    parser.add_argument("--faults", default="", help="synthetic only: comma-separated answer,duplicate,timestamp,alias")
    parser.add_argument("--revise", help="modify:<event_or_evidence_id>:0|1 or revoke:<id>. "
                        "Both IDs revise every KC of the entire event.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--list-evidence", type=int, metavar="N")
    args = parser.parse_args()
    try:
        if args.list_evidence is not None and args.revise:
            parser.error("choose either --list-evidence or --revise")
        if args.list_evidence is None and not args.revise:
            parser.error("--revise or --list-evidence is required")
        faults = tuple(filter(None, args.faults.split(",")))
        source, events = load_events(args.source, args.student, faults=faults)
        info = {"source": args.source, "student": args.student}
        if faults:
            info["fault_ledger"] = [row for row in source.fault_ledger if row["student_id"] == args.student]
        if args.list_evidence is not None:
            print(json.dumps({**info,
                              "evidence": evidence_rows(events, args.list_evidence)}, ensure_ascii=False, indent=2))
            return
        result = run_repair(events, parse_revision(args.revise, events), parameters(args.source, args.student))
        print(json.dumps({**info, **result}, ensure_ascii=False, indent=2))
        if not result["consistency_pass"]:
            raise SystemExit(1)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
