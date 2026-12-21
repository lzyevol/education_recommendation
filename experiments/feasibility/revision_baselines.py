"""B1: independent full replay for frozen, per-target capped BKT states.

Only source folds 0--3 are loaded by ``load_development_student``.  A target's
answer never updates its own state.  The target at effective position t<200 has
empty history; subsequent targets replay at most the preceding 199 effective
events, omitting history with the same (question, ordered KCs, timestamp) key.
The virtual terminal target has no key and is reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter_ns
from typing import Iterable, Literal

from experiments.window_scorer import _posterior
from src.knowledge.estimator import BKTParameters


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = PROJECT_ROOT / "experiments" / "results" / "splits" / "folds.json"
REFIT_PATH = PROJECT_ROOT / "experiments" / "results" / "bkt_refit" / "report.json"
DEVELOPMENT_PATH = (PROJECT_ROOT / "data" / "raw" / "XES3G5M" /
                    "question_level" / "train_valid_sequences_quelevel.csv")
G = 0.20
T = 0.05
S = 0.15
HISTORY_LIMIT = 199
STRUCTURAL_COLD_TARGETS = 200


@dataclass(frozen=True, slots=True)
class ReplayEvent:
    event_id: str
    student_id: int
    question_id: int
    kcs: tuple[int, ...]
    correct: int
    timestamp: int
    original_position: int
    source_file: str
    source_row: int
    source_position: int
    content_version: int = 0

    def __post_init__(self) -> None:
        if not self.event_id or not isinstance(self.event_id, str):
            raise ValueError("event_id must be nonempty")
        if type(self.student_id) is not int or self.student_id < 0:
            raise ValueError("student_id must be a nonnegative integer")
        if type(self.question_id) is not int or self.question_id < 0:
            raise ValueError("question_id must be a nonnegative integer")
        if not isinstance(self.kcs, tuple) or not self.kcs or any(
            type(k) is not int or k < 0 for k in self.kcs
        ) or len(self.kcs) != len(set(self.kcs)):
            raise ValueError("kcs must be distinct nonnegative integers")
        if type(self.correct) is not int or self.correct not in (0, 1):
            raise ValueError("correct must be 0 or 1")
        if type(self.timestamp) is not int or self.timestamp <= 0:
            raise ValueError("timestamp must be a positive integer")
        if type(self.original_position) is not int or self.original_position < 0:
            raise ValueError("original_position must be a nonnegative integer")
        if not self.source_file or any(
            type(value) is not int or value < 0
            for value in (self.source_row, self.source_position, self.content_version)
        ):
            raise ValueError("invalid source or content version")

    @property
    def leak_key(self) -> tuple[int, tuple[int, ...], int]:
        return self.question_id, self.kcs, self.timestamp


@dataclass(frozen=True, slots=True)
class Revision:
    kind: Literal["modify", "revoke"]
    event_id: str
    new_correct: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("modify", "revoke") or not self.event_id:
            raise ValueError("revision must identify a modify/revoke event")
        if self.kind == "modify":
            if type(self.new_correct) is not int or self.new_correct not in (0, 1):
                raise ValueError("modify needs a 0/1 answer")
        elif self.new_correct is not None:
            raise ValueError("revoke does not take a new answer")


@dataclass(frozen=True, slots=True)
class ReplayCost:
    """Counts include repeated visits to an event in different target windows.

    Examined counts candidate history events before leakage exclusion; replayed
    counts eligible history events once per target regardless of KC count; BKT
    updates counts one pure BKT call per eligible event-KC pair.
    """

    elapsed_ns: int
    history_events_examined: int
    replayed_events: int
    bkt_updates: int


@dataclass(frozen=True, slots=True)
class TargetState:
    event_id: str
    original_position: int | None
    effective_position: int
    mastery: tuple[float, ...]
    history_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SourceRef:
    event_id: str
    source_file: str
    source_row: int
    source_position: int
    original_position: int
    content_version: int


@dataclass(frozen=True, slots=True)
class ReplaySnapshot:
    student_id: int
    version: int
    kcs: tuple[int, ...]
    events: tuple[ReplayEvent, ...]
    targets: tuple[TargetState, ...]
    terminal: TargetState
    cost: ReplayCost

    def iter_states(self):
        """Yield stable (student, KC, original position/END) comparison keys."""
        for target in (*self.targets, self.terminal):
            stable_position = ("END" if target.original_position is None
                               else target.original_position)
            for kc, value, count in zip(self.kcs, target.mastery,
                                        target.history_counts):
                yield ((self.student_id, kc, stable_position), value, count)

    def state(self, event_id: str, kc: int) -> float:
        """Return one real-target or END_u state, including unobserved KCs."""
        try:
            column = self.kcs.index(kc)
        except ValueError as exc:
            raise KeyError((event_id, kc)) from exc
        if event_id == self.terminal.event_id:
            return self.terminal.mastery[column]
        for target in self.targets:
            if target.event_id == event_id:
                return target.mastery[column]
        raise KeyError((event_id, kc))

    def provenance(self, event_id: str, kc: int) -> tuple[SourceRef, ...]:
        """Query the exact effective source observations used for one state."""
        if kc not in self.kcs:
            raise KeyError((event_id, kc))
        if event_id == self.terminal.event_id:
            position = len(self.events)
            key = None
        else:
            position = next((i for i, event in enumerate(self.events)
                             if event.event_id == event_id), None)
            if position is None:
                raise KeyError((event_id, kc))
            key = self.events[position].leak_key
        if position < STRUCTURAL_COLD_TARGETS:
            return ()
        history = self.events[max(0, position - HISTORY_LIMIT):position]
        return tuple(SourceRef(event.event_id, event.source_file, event.source_row,
                               event.source_position, event.original_position,
                               event.content_version)
                     for event in history
                     if kc in event.kcs and (key is None or event.leak_key != key))

    def as_dict(self) -> dict:
        """Serialize states and costs; provenance remains queryable by source ID."""
        return {
            "student_id": self.student_id,
            "version": self.version,
            "kcs": list(self.kcs),
            "events": [asdict(event) for event in self.events],
            "targets": [asdict(target) for target in self.targets],
            "terminal": asdict(self.terminal),
            "cost": asdict(self.cost),
        }


@dataclass(frozen=True, slots=True)
class RevisionReplay:
    revision: Revision
    before: ReplaySnapshot
    after: ReplaySnapshot
    source_event: ReplayEvent

    @property
    def surviving_ids(self) -> tuple[str, ...]:
        return tuple(event.event_id for event in self.after.events)

    def as_dict(self) -> dict:
        return {
            "revision": asdict(self.revision),
            "source_event": asdict(self.source_event),
            "before": self.before.as_dict(),
            "after": self.after.as_dict(),
        }


def _validated_events(events: Iterable[ReplayEvent], student_id: int,
                      *, original_history: bool = False) -> tuple[ReplayEvent, ...]:
    ordered = tuple(events)
    ids: set[str] = set()
    previous_position = -1
    for index, event in enumerate(ordered):
        if event.student_id != student_id:
            raise ValueError("mixed student histories are forbidden")
        if event.event_id in ids:
            raise ValueError(f"duplicate event_id: {event.event_id}")
        if event.event_id == f"END_{student_id}":
            raise ValueError("event_id collides with reserved terminal ID")
        if event.original_position <= previous_position:
            raise ValueError("events must retain strict source sequence order")
        if original_history and event.original_position != index:
            raise ValueError("original history positions must be 0..n-1")
        ids.add(event.event_id)
        previous_position = event.original_position
    return ordered


def _universe(events: tuple[ReplayEvent, ...],
              kcs: Iterable[int] | None) -> tuple[int, ...]:
    result = tuple(sorted(set(kcs if kcs is not None
                              else (kc for event in events for kc in event.kcs))))
    if any(type(kc) is not int or kc < 0 for kc in result):
        raise ValueError("KC universe must contain nonnegative integers")
    if any(kc not in result for event in events for kc in event.kcs):
        raise ValueError("KC universe omits an observed KC")
    return result


def _target_state(events: tuple[ReplayEvent, ...], position: int,
                  kcs: tuple[int, ...], params: BKTParameters
                  ) -> tuple[tuple[float, ...], tuple[int, ...], int, int, int]:
    mastery = {kc: params.initial_mastery for kc in kcs}
    counts = {kc: 0 for kc in kcs}
    if position < STRUCTURAL_COLD_TARGETS:
        return (tuple(mastery[kc] for kc in kcs),
                tuple(counts[kc] for kc in kcs), 0, 0, 0)
    key = events[position].leak_key if position < len(events) else None
    history = events[max(0, position - HISTORY_LIMIT):position]
    applied = updates = 0
    for event in history:
        if key is not None and event.leak_key == key:
            continue
        applied += 1
        for kc in event.kcs:
            prior = mastery[kc]
            prediction = prior * (1 - params.slip) + (1 - prior) * params.guess
            mastery[kc] = _posterior(prior, prediction, event.correct, params)
            counts[kc] += 1
            updates += 1
    return (tuple(mastery[kc] for kc in kcs), tuple(counts[kc] for kc in kcs),
            len(history), applied, updates)


def full_replay(events: Iterable[ReplayEvent], *, student_id: int,
                params: BKTParameters, version: int = 0,
                kc_universe: Iterable[int] | None = None) -> ReplaySnapshot:
    """Recompute every target and terminal from effective history, with no cache."""
    if type(version) is not int or version < 0:
        raise ValueError("version must be a nonnegative integer")
    if (params.guess, params.transition, params.slip) != (G, T, S):
        raise ValueError("Phase 0 requires fixed G=0.20, T=0.05, S=0.15")
    ordered = _validated_events(events, student_id)
    kcs = _universe(ordered, kc_universe)
    started = perf_counter_ns()
    targets: list[TargetState] = []
    considered = replayed = updates = 0
    for position, event in enumerate(ordered):
        values, counts, n_considered, n_replayed, n_updates = _target_state(
            ordered, position, kcs, params)
        targets.append(TargetState(event.event_id, event.original_position,
                                   position, values, counts))
        considered += n_considered
        replayed += n_replayed
        updates += n_updates
    values, counts, n_considered, n_replayed, n_updates = _target_state(
        ordered, len(ordered), kcs, params)
    terminal = TargetState(f"END_{student_id}", None, len(ordered), values, counts)
    considered += n_considered
    replayed += n_replayed
    updates += n_updates
    cost = ReplayCost(perf_counter_ns() - started, considered, replayed, updates)
    return ReplaySnapshot(student_id, version, kcs, ordered, tuple(targets), terminal, cost)


def apply_revision(events: Iterable[ReplayEvent], *, student_id: int,
                   revision: Revision) -> tuple[tuple[ReplayEvent, ...], ReplayEvent]:
    """Create version 1 without mutating version 0; revoke removes the full event."""
    original = _validated_events(events, student_id, original_history=True)
    matches = [event for event in original if event.event_id == revision.event_id]
    if not matches:
        raise KeyError(revision.event_id)
    source = matches[0]
    if revision.kind == "modify" and revision.new_correct == source.correct:
        raise ValueError("modify must change the answer")
    after = tuple(
        replace(event, correct=revision.new_correct, content_version=1)
        if event.event_id == revision.event_id and revision.kind == "modify"
        else event
        for event in original
        if not (event.event_id == revision.event_id and revision.kind == "revoke")
    )
    return after, source


def replay_revision(events: Iterable[ReplayEvent], *, student_id: int,
                    params: BKTParameters, revision: Revision) -> RevisionReplay:
    """Save independent pre/post B1 states, source version and repair cost."""
    original = _validated_events(events, student_id, original_history=True)
    kcs = _universe(original, None)
    revised, source = apply_revision(original, student_id=student_id, revision=revision)
    before = full_replay(original, student_id=student_id, params=params,
                         version=0, kc_universe=kcs)
    after = full_replay(revised, student_id=student_id, params=params,
                        version=1, kc_universe=kcs)
    return RevisionReplay(revision, before, after, source)


def load_frozen_parameters() -> tuple[dict[int, int], dict[int, BKTParameters]]:
    """Map source-fold-0..3 students to all five *outer* fold L0 estimates."""
    split_bytes = SPLITS_PATH.read_bytes()
    splits = json.loads(split_bytes)
    report = json.loads(REFIT_PATH.read_text(encoding="utf-8"))
    if hashlib.sha256(split_bytes).hexdigest() != report["split_sha256"]:
        raise ValueError("split file differs from refit report SHA-256")
    if splits["source_folds"] != [0, 1, 2, 3] or splits["outer_fold_count"] != 5:
        raise ValueError("development split does not match frozen protocol")
    if report["protocol"] != "sliding_200_capped" or report["fixed_anchors"] != {
        "guess": G, "transition": T
    }:
        raise ValueError("refit report does not match frozen capped protocol")
    assignments: dict[int, int] = {}
    for outer in splits["outer_folds"]:
        fold = outer["fold"]
        for uid in outer["eval_student_ids"]:
            if uid in assignments:
                raise ValueError(f"student appears in multiple outer folds: {uid}")
            assignments[uid] = fold
    if len(assignments) != splits["student_count"]:
        raise ValueError("outer fold student count mismatch")
    parameters = {
        row["outer_fold"]: BKTParameters(
            initial_mastery=row["selected_l0"], transition=T, guess=G, slip=S)
        for row in report["outer_parameters"]
        if row["selected_slip"] == S
    }
    if set(parameters) != set(range(5)) or set(assignments.values()) != set(range(5)):
        raise ValueError("all five outer fold parameters are required")
    return assignments, parameters


def load_development_student(student_id: int) -> tuple[tuple[ReplayEvent, ...],
                                                       int, BKTParameters]:
    """Read one source-fold-0..3 student from the published question sequence."""
    assignments, parameters = load_frozen_parameters()
    if student_id not in assignments:
        raise KeyError(f"student {student_id} is not in development source folds 0..3")
    from experiments.reset_protocol import stream_interactions

    events = []
    for position, item in enumerate(stream_interactions(
        DEVELOPMENT_PATH, test_windows=False, student_ids={student_id}
    )):
        source, row, source_position = item.event_id.removeprefix("xes3g5m:").rsplit(":", 2)
        events.append(ReplayEvent(item.event_id, item.student_id, item.question_id,
                                  item.kcs, item.correct, item.timestamp, position,
                                  source, int(row), int(source_position)))
    if not events:
        raise ValueError(f"development student {student_id} has no events")
    fold = assignments[student_id]
    return tuple(events), fold, parameters[fold]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-BKT B1 capped revision replay")
    parser.add_argument("--student-id", type=int, required=True)
    parser.add_argument("--kind", choices=("modify", "revoke"), required=True)
    parser.add_argument("--original-position", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    events, outer_fold, params = load_development_student(args.student_id)
    if args.original_position not in range(len(events)):
        parser.error("original position is outside the student's history")
    source = events[args.original_position]
    revision = Revision(args.kind, source.event_id,
                        1 - source.correct if args.kind == "modify" else None)
    pair = replay_revision(events, student_id=args.student_id,
                           params=params, revision=revision)
    output = {"outer_fold": outer_fold, "parameters": asdict(params), **pair.as_dict()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"student_id": args.student_id, "outer_fold": outer_fold,
                      "event_count_before": len(pair.before.events),
                      "event_count_after": len(pair.after.events),
                      "before_cost": asdict(pair.before.cost),
                      "after_cost": asdict(pair.after.cost),
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
