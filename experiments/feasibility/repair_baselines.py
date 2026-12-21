"""B1--B4 ordinary replay baselines under the frozen capped BKT protocol.

The two workloads are explicit: ``scope='all'`` maintains every surviving
historical target plus END; ``scope='terminal'`` repairs only the current END
vector.  All four methods use the same source history and pure BKT update.
Checkpoints are fixed at every 16 eligible history events (B2) or KC
observations (B4), within *one target window*.  Cross-target checkpoints are
invalid because windows and leakage keys differ.
"""

from __future__ import annotations

import pickle
import tracemalloc
from dataclasses import dataclass, replace
from time import perf_counter_ns
from typing import Callable, Literal

from experiments.feasibility.revision_baselines import (
    G, T, S, HISTORY_LIMIT, STRUCTURAL_COLD_TARGETS, ReplayCost, ReplayEvent,
    ReplaySnapshot, Revision, TargetState, _posterior, _target_state,
    _validated_events, _universe, apply_revision, full_replay,
)
from src.knowledge.estimator import BKTParameters


CHECKPOINT_INTERVAL = 16
Mode = Literal["B1", "B2", "B3", "B4"]
Scope = Literal["all", "terminal"]


@dataclass(frozen=True, slots=True)
class Checkpoint:
    through: int
    mastery: tuple[float, ...]
    history_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TargetCache:
    leak_key: tuple[int, tuple[int, ...], int] | None
    eligible: tuple[ReplayEvent, ...]
    by_kc: dict[int, tuple[ReplayEvent, ...]]
    event_checkpoints: tuple[Checkpoint, ...]
    kc_checkpoints: dict[int, tuple[Checkpoint, ...]]


@dataclass(frozen=True, slots=True)
class StorageCost:
    """Serialized protocol-5 bytes; comparable persistent-size proxy."""

    base_state_bytes: int
    index_bytes: int
    checkpoint_bytes: int
    total_bytes: int
    checkpoint_count: int


@dataclass(frozen=True, slots=True)
class BuildCost:
    elapsed_ns: int
    storage: StorageCost


@dataclass(frozen=True, slots=True)
class RepairCost:
    elapsed_ns: int
    history_events_examined: int
    replayed_events: int
    bkt_updates: int
    target_vectors_recomputed: int
    kc_states_recomputed: int
    scope: Scope


@dataclass(frozen=True, slots=True)
class RepairResult:
    mode: Mode
    revision: Revision
    before: ReplaySnapshot
    after: ReplaySnapshot
    source_event: ReplayEvent
    cost: RepairCost


@dataclass(frozen=True, slots=True)
class TerminalRepairResult:
    mode: Mode
    revision: Revision
    before: TargetState
    after: TargetState
    source_event: ReplayEvent
    cost: RepairCost


@dataclass(frozen=True, slots=True)
class AppendCost:
    elapsed_ns: int
    history_events_examined: int
    bkt_updates: int
    added_serialized_bytes: int
    new_kc: bool


@dataclass(slots=True)
class PreparedBaseline:
    mode: Mode
    scope: Scope
    student_id: int
    params: BKTParameters
    events: tuple[ReplayEvent, ...]
    before: ReplaySnapshot
    caches: dict[str, TargetCache]
    source_by_id: dict[str, ReplayEvent]
    build: BuildCost


def _step(mastery: float, answer: int, params: BKTParameters) -> float:
    prediction = mastery * (1 - params.slip) + (1 - mastery) * params.guess
    return _posterior(mastery, prediction, answer, params)


def _eligible(events: tuple[ReplayEvent, ...], position: int
              ) -> tuple[tuple[ReplayEvent, ...], int]:
    if position < STRUCTURAL_COLD_TARGETS:
        return (), 0
    raw = events[max(0, position - HISTORY_LIMIT):position]
    key = events[position].leak_key if position < len(events) else None
    return tuple(event for event in raw if key is None or event.leak_key != key), len(raw)


def _by_kc(eligible: tuple[ReplayEvent, ...]) -> dict[int, tuple[ReplayEvent, ...]]:
    grouped: dict[int, list[ReplayEvent]] = {}
    for event in eligible:
        for kc in event.kcs:
            grouped.setdefault(kc, []).append(event)
    return {kc: tuple(group) for kc, group in grouped.items()}


def _make_cache(events: tuple[ReplayEvent, ...], position: int,
                kcs: tuple[int, ...], params: BKTParameters, mode: Mode) -> TargetCache:
    eligible, _ = _eligible(events, position)
    key = events[position].leak_key if position < len(events) else None
    by_kc = _by_kc(eligible) if mode in ("B3", "B4") else {}
    event_points: list[Checkpoint] = []
    kc_points: dict[int, tuple[Checkpoint, ...]] = {}
    if mode == "B2":
        values = {kc: params.initial_mastery for kc in kcs}
        counts = {kc: 0 for kc in kcs}
        for index, event in enumerate(eligible, 1):
            for kc in event.kcs:
                values[kc] = _step(values[kc], event.correct, params)
                counts[kc] += 1
            if index % CHECKPOINT_INTERVAL == 0:
                event_points.append(Checkpoint(index,
                                               tuple(values[kc] for kc in kcs),
                                               tuple(counts[kc] for kc in kcs)))
    elif mode == "B4":
        for kc, observations in by_kc.items():
            value = params.initial_mastery
            points: list[Checkpoint] = []
            for index, event in enumerate(observations, 1):
                value = _step(value, event.correct, params)
                if index % CHECKPOINT_INTERVAL == 0:
                    points.append(Checkpoint(index, (value,), (index,)))
            if points:
                kc_points[kc] = tuple(points)
    return TargetCache(key, eligible, by_kc, tuple(event_points), kc_points)


def _storage(before: ReplaySnapshot, caches: dict[str, TargetCache]) -> StorageCost:
    base = (before.events, before.targets, before.terminal)
    index = ({event.event_id: event.original_position for event in before.events},
             tuple((key, cache.leak_key, cache.eligible, cache.by_kc)
                   for key, cache in caches.items()))
    checkpoints = tuple((key, cache.event_checkpoints, cache.kc_checkpoints)
                        for key, cache in caches.items())
    checkpoint_count = sum(len(cache.event_checkpoints) +
                           sum(len(points) for points in cache.kc_checkpoints.values())
                           for cache in caches.values())
    return StorageCost(len(pickle.dumps(base, protocol=5)),
                       len(pickle.dumps(index, protocol=5)),
                       len(pickle.dumps(checkpoints, protocol=5)),
                       len(pickle.dumps((base, index, checkpoints), protocol=5)),
                       checkpoint_count)


def prepare(events: tuple[ReplayEvent, ...], *, student_id: int,
            params: BKTParameters, mode: Mode,
            scope: Scope = "all") -> PreparedBaseline:
    """Build all version-0 states and the mode's ordinary index/checkpoints."""
    if mode not in ("B1", "B2", "B3", "B4"):
        raise ValueError(f"unknown baseline {mode}")
    if scope not in ("all", "terminal"):
        raise ValueError("scope must be all or terminal")
    if (params.guess, params.transition, params.slip) != (G, T, S):
        raise ValueError("Phase 0 requires fixed G=0.20, T=0.05, S=0.15")
    original = _validated_events(events, student_id, original_history=True)
    started = perf_counter_ns()
    if scope == "all":
        before = full_replay(original, student_id=student_id, params=params,
                             version=0)
    else:
        kcs = _universe(original, None)
        values, counts, examined, replayed, updates = _target_state(
            original, len(original), kcs, params)
        end = TargetState(f"END_{student_id}", None, len(original), values, counts)
        before = ReplaySnapshot(student_id, 0, kcs, original, (), end,
                                ReplayCost(0, examined, replayed, updates))
    caches = {}
    if mode != "B1":
        if scope == "all":
            for position, event in enumerate(original):
                caches[event.event_id] = _make_cache(original, position,
                                                      before.kcs, params, mode)
        caches[before.terminal.event_id] = _make_cache(
            original, len(original), before.kcs, params, mode)
    source_by_id = {event.event_id: event for event in original}
    build_ns = perf_counter_ns() - started
    return PreparedBaseline(mode, scope, student_id, params, original, before,
                            caches, source_by_id,
                            BuildCost(build_ns, _storage(before, caches)))


class _RevisionView:
    """O(1) event lookup and O(window) slicing without copying an n-event log."""

    def __init__(self, original: tuple[ReplayEvent, ...], source: ReplayEvent,
                 revision: Revision) -> None:
        self.original = original
        self.source_position = source.original_position
        self.revision = revision
        self.replacement = (replace(source, correct=revision.new_correct,
                                    content_version=1)
                            if revision.kind == "modify" else None)

    def __len__(self) -> int:
        return len(self.original) - (self.revision.kind == "revoke")

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if index not in range(len(self)):
            raise IndexError(index)
        if self.revision.kind == "modify" and index == self.source_position:
            return self.replacement
        return self.original[index + (self.revision.kind == "revoke" and
                                      index >= self.source_position)]


def _resolve_source(prepared: PreparedBaseline, revision: Revision) -> ReplayEvent:
    try:
        source = prepared.source_by_id[revision.event_id]
    except KeyError as exc:
        raise KeyError(revision.event_id) from exc
    if revision.kind == "modify" and source.correct == revision.new_correct:
        raise ValueError("modify must change the answer")
    return source


def _terminal_unaffected(n: int, source_position: int,
                         revision: Revision) -> bool:
    if n < STRUCTURAL_COLD_TARGETS:
        return True
    if revision.kind == "modify":
        return source_position < n - HISTORY_LIMIT
    return n - 1 >= STRUCTURAL_COLD_TARGETS and source_position < n - HISTORY_LIMIT


def _valid_prefix(old: tuple[ReplayEvent, ...], new: tuple[ReplayEvent, ...],
                  length: int) -> bool:
    return length <= len(new) and old[:length] == new[:length]


def _restore_checkpoint(points: tuple[Checkpoint, ...],
                        old: tuple[ReplayEvent, ...],
                        new: tuple[ReplayEvent, ...]) -> Checkpoint | None:
    for point in reversed(points):
        if _valid_prefix(old, new, point.through):
            return point
    return None


@dataclass(frozen=True, slots=True)
class _TargetWork:
    target: TargetState
    examined: int
    replayed: int
    updates: int
    vector_recomputed: int
    kc_recomputed: int


def _repair_target(prepared: PreparedBaseline,
                   revised: tuple[ReplayEvent, ...], position: int,
                   old_target: TargetState) -> _TargetWork:
    """Repair one real target or END using only valid within-window prefixes."""
    mode = prepared.mode
    cache = prepared.caches[old_target.event_id]
    new_eligible, examined = _eligible(revised, position)
    new_key = revised[position].leak_key if position < len(revised) else None
    original_position = (revised[position].original_position
                         if position < len(revised) else None)
    if cache.leak_key == new_key and cache.eligible == new_eligible:
        return _TargetWork(TargetState(old_target.event_id, original_position,
                                       position, old_target.mastery,
                                       old_target.history_counts),
                           examined, 0, 0, 0, 0)

    kcs = prepared.before.kcs
    params = prepared.params
    if mode == "B2":
        point = (_restore_checkpoint(cache.event_checkpoints, cache.eligible,
                                     new_eligible) if cache.leak_key == new_key
                 else None)
        start = point.through if point is not None else 0
        values = (list(point.mastery) if point is not None
                  else [params.initial_mastery] * len(kcs))
        counts = (list(point.history_counts) if point is not None
                  else [0] * len(kcs))
        columns = {kc: col for col, kc in enumerate(kcs)}
        updates = 0
        for event in new_eligible[start:]:
            for kc in event.kcs:
                col = columns[kc]
                values[col] = _step(values[col], event.correct, params)
                counts[col] += 1
                updates += 1
        target = TargetState(old_target.event_id, original_position, position,
                             tuple(values), tuple(counts))
        return _TargetWork(target, examined, len(new_eligible) - start,
                           updates, 1, len(kcs))

    # B3/B4: compare actual per-KC histories; Revoke may bring a new left-edge
    # event into the window, so this is not limited to the revoked event's KCs.
    new_by_kc = _by_kc(new_eligible)
    changed = [kc for kc in kcs if cache.by_kc.get(kc, ()) != new_by_kc.get(kc, ())]
    if not changed:
        return _TargetWork(TargetState(old_target.event_id, original_position,
                                       position, old_target.mastery,
                                       old_target.history_counts),
                           examined, 0, 0, 0, 0)
    values = list(old_target.mastery)
    counts = list(old_target.history_counts)
    columns = {kc: col for col, kc in enumerate(kcs)}
    replayed_ids: set[str] = set()
    updates = 0
    for kc in changed:
        old_observations = cache.by_kc.get(kc, ())
        new_observations = new_by_kc.get(kc, ())
        point = (_restore_checkpoint(cache.kc_checkpoints.get(kc, ()),
                                     old_observations, new_observations)
                 if mode == "B4" and cache.leak_key == new_key else None)
        start = point.through if point is not None else 0
        value = point.mastery[0] if point is not None else params.initial_mastery
        for event in new_observations[start:]:
            value = _step(value, event.correct, params)
            replayed_ids.add(event.event_id)
            updates += 1
        col = columns[kc]
        values[col] = value
        counts[col] = len(new_observations)
    target = TargetState(old_target.event_id, original_position, position,
                         tuple(values), tuple(counts))
    return _TargetWork(target, examined, len(replayed_ids), updates, 1,
                       len(changed))


def _might_change(original_position: int, revised_position: int,
                  revision_position: int, revision: Revision) -> bool:
    if original_position <= revision_position:
        return False
    if revised_position < STRUCTURAL_COLD_TARGETS and original_position < STRUCTURAL_COLD_TARGETS:
        return False
    # A modification can be in at most 199 subsequent windows. A revoke may
    # also change the hot/cold boundary and the newly admitted leftmost event.
    return original_position <= revision_position + (
        HISTORY_LIMIT if revision.kind == "modify" else HISTORY_LIMIT + 1)


def repair(prepared: PreparedBaseline, revision: Revision,
           *, scope: Scope | None = None) -> RepairResult | TerminalRepairResult:
    """Apply one revision and measure the complete repair call.

    B1/all performs independent full replay. B1/terminal replays only END's
    last <=199 events. Other modes reuse cached states only after checking
    target-key and exact (event ID, answer, version) history prefixes.
    """
    scope = prepared.scope if scope is None else scope
    if scope not in ("all", "terminal"):
        raise ValueError("scope must be all or terminal")
    if scope == "all" and prepared.scope != "all":
        raise ValueError("terminal-only preparation has no historical target cache")
    started = perf_counter_ns()
    source = _resolve_source(prepared, revision)
    kcs = prepared.before.kcs
    if scope == "terminal":
        n = len(prepared.events)
        effective_n = n - (revision.kind == "revoke")
        if prepared.mode != "B1" and _terminal_unaffected(
            n, source.original_position, revision
        ):
            old = prepared.before.terminal
            after_end = TargetState(old.event_id, None, effective_n,
                                    old.mastery, old.history_counts)
            cost = RepairCost(perf_counter_ns() - started, 0, 0, 0, 0, 0,
                              scope)
            return TerminalRepairResult(prepared.mode, revision, old, after_end,
                                        source, cost)
        revised = _RevisionView(prepared.events, source, revision)
        if prepared.mode == "B1":
            values, counts, examined, replayed, updates = _target_state(
                revised, len(revised), kcs, prepared.params)
            after_end = TargetState(prepared.before.terminal.event_id, None,
                                    len(revised), values, counts)
            cost = RepairCost(perf_counter_ns() - started, examined, replayed,
                              updates, 1, len(kcs), scope)
            return TerminalRepairResult("B1", revision, prepared.before.terminal,
                                        after_end, source, cost)
        work = _repair_target(prepared, revised, len(revised),
                              prepared.before.terminal)
        cost = RepairCost(perf_counter_ns() - started, work.examined,
                          work.replayed, work.updates, work.vector_recomputed,
                          work.kc_recomputed, scope)
        return TerminalRepairResult(prepared.mode, revision,
                                    prepared.before.terminal, work.target,
                                    source, cost)

    revised, source = apply_revision(prepared.events, student_id=prepared.student_id,
                                     revision=revision)
    if prepared.mode == "B1":
        after = full_replay(revised, student_id=prepared.student_id,
                            params=prepared.params, version=1,
                            kc_universe=kcs)
        cost = RepairCost(perf_counter_ns() - started,
                          after.cost.history_events_examined,
                          after.cost.replayed_events, after.cost.bkt_updates,
                          len(after.targets) + 1, (len(after.targets) + 1) * len(kcs),
                          scope)
        return RepairResult("B1", revision, prepared.before, after, source, cost)

    old_targets = {target.event_id: target for target in prepared.before.targets}
    examined = replayed = updates = vectors = kc_states = 0
    targets: list[TargetState] = []
    for position, event in enumerate(revised):
        old_target = old_targets[event.event_id]
        if _might_change(event.original_position, position,
                         source.original_position, revision):
            work = _repair_target(prepared, revised, position, old_target)
            target = work.target
            examined += work.examined
            replayed += work.replayed
            updates += work.updates
            vectors += work.vector_recomputed
            kc_states += work.kc_recomputed
        else:
            target = TargetState(event.event_id, event.original_position, position,
                                 old_target.mastery, old_target.history_counts)
        targets.append(target)
    terminal_work = _repair_target(prepared, revised, len(revised),
                                   prepared.before.terminal)
    examined += terminal_work.examined
    replayed += terminal_work.replayed
    updates += terminal_work.updates
    vectors += terminal_work.vector_recomputed
    kc_states += terminal_work.kc_recomputed
    elapsed = perf_counter_ns() - started
    cost = RepairCost(elapsed, examined, replayed, updates, vectors, kc_states,
                      scope)
    after = ReplaySnapshot(prepared.student_id, 1, kcs, revised, tuple(targets),
                           terminal_work.target,
                           ReplayCost(elapsed, examined, replayed, updates))
    return RepairResult(prepared.mode, revision, prepared.before, after,
                        source, cost)


def _expand(values: tuple, old_kcs: tuple[int, ...],
            new_kcs: tuple[int, ...], default) -> tuple:
    lookup = dict(zip(old_kcs, values))
    return tuple(lookup.get(kc, default) for kc in new_kcs)


def measure_normal_append(prepared: PreparedBaseline,
                          event: ReplayEvent) -> AppendCost:
    """Dry-run one online append, timing only the required incremental work.

    Existing KCs require a new target (all scope only) and END. A new KC in
    the dense all-state workload adds an L0/zero column to old target vectors
    and B2 checkpoints, without replaying their old histories. Terminal-only
    preparation updates END alone. Serialized net storage growth is measured
    separately from append latency.
    """
    # A live service already owns mutable containers. Copy them before the
    # trial so timing includes O(1) append/index/cache publication rather than
    # the artificial O(n) cost of copying an immutable benchmark fixture.
    live_events = list(prepared.events)
    live_ids = dict(prepared.source_by_id)
    live_targets = list(prepared.before.targets)
    live_caches = dict(prepared.caches)
    started = perf_counter_ns()
    if event.student_id != prepared.student_id or event.original_position != len(live_events):
        raise ValueError("append needs the next source position of this student")
    if event.event_id == prepared.before.terminal.event_id or event.event_id in live_ids:
        raise ValueError("append event_id is duplicate or reserved")
    live_events.append(event)
    live_ids[event.event_id] = event
    old_kcs = prepared.before.kcs
    kcs = tuple(sorted(set(old_kcs).union(event.kcs)))
    new_kc = kcs != old_kcs
    if new_kc and prepared.scope == "all":
        for index, target in enumerate(live_targets):
            live_targets[index] = TargetState(
                target.event_id, target.original_position,
                target.effective_position,
                _expand(target.mastery, old_kcs, kcs,
                        prepared.params.initial_mastery),
                _expand(target.history_counts, old_kcs, kcs, 0))
        if prepared.mode == "B2":
            for key, cache in prepared.caches.items():
                if key == prepared.before.terminal.event_id:
                    continue
                live_caches[key] = replace(
                    cache, event_checkpoints=tuple(Checkpoint(
                        point.through,
                        _expand(point.mastery, old_kcs, kcs,
                                prepared.params.initial_mastery),
                        _expand(point.history_counts, old_kcs, kcs, 0))
                        for point in cache.event_checkpoints))
    if prepared.scope == "all":
        values1, counts1, n1, _, u1 = _target_state(
            live_events, len(prepared.events), kcs, prepared.params)
        new_target = TargetState(event.event_id, event.original_position,
                                 len(prepared.events), values1, counts1)
        live_targets.append(new_target)
    else:
        n1 = u1 = 0
    values2, counts2, n2, _, u2 = _target_state(
        live_events, len(live_events), kcs, prepared.params)
    new_terminal = TargetState(f"END_{prepared.student_id}", None,
                               len(live_events), values2, counts2)
    new_caches = {}
    if prepared.mode != "B1":
        if prepared.scope == "all":
            new_caches[event.event_id] = _make_cache(
                live_events, len(prepared.events), kcs, prepared.params,
                prepared.mode)
        new_caches[f"END_{prepared.student_id}"] = _make_cache(
            live_events, len(live_events), kcs, prepared.params, prepared.mode)
    cache_examined = sum(
        min(HISTORY_LIMIT, len(prepared.events)
            if key == event.event_id else len(live_events))
        for key in new_caches
        if (len(prepared.events) if key == event.event_id
            else len(live_events)) >= STRUCTURAL_COLD_TARGETS)
    checkpoint_updates = (sum(len(source.kcs) for cache in new_caches.values()
                              for source in cache.eligible)
                          if prepared.mode in ("B2", "B4") else 0)
    live_caches.update(new_caches)
    live_snapshot = ReplaySnapshot(prepared.student_id, 0, kcs,
                                   live_events, live_targets, new_terminal,
                                   ReplayCost(0, 0, 0, 0))
    elapsed = perf_counter_ns() - started
    # Serialize only after stopping the maintenance clock. The old END cache
    # is replaced, so the byte figure is net growth, not double counting.
    storage_snapshot = replace(live_snapshot,
                               events=tuple(live_events),
                               targets=tuple(live_targets))
    added_bytes = (_storage(storage_snapshot, live_caches).total_bytes -
                   prepared.build.storage.total_bytes)
    return AppendCost(elapsed, n1 + n2 + cache_examined,
                      u1 + u2 + checkpoint_updates, added_bytes, new_kc)


def measure_peak_traced_bytes(call: Callable[[], object]) -> tuple[object, int]:
    """Run a separate memory trial; do not mix its timing with latency trials."""
    if tracemalloc.is_tracing():
        raise RuntimeError("peak-memory trial requires tracemalloc to be inactive")
    tracemalloc.start()
    try:
        value = call()
        _, peak = tracemalloc.get_traced_memory()
        return value, peak
    finally:
        tracemalloc.stop()
