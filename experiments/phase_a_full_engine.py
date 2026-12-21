"""Student-cumulative, prequential A-E replay for PROTOCOL §9 v4/v5.

The first 200 interactions are scored from the prior but become available
history after their own score.  Later targets use the entire preceding student
sequence, excluding history with the target's (question, KCs, timestamp) key.

E is an explanatory, prefix-matched random control. Each KC observation gets
an independent seeded priority when it occurs. Before a target, E defers the
lowest-priority K observations in that student's *available prior history*,
where K is C's first-conflict count on the same prior history. Thus its count
matches C at every target and the sample is uniform conditional on K, without
looking at the target or future answers. E's mask may reselect an older
observation as the prefix grows; its state is recomputed from accumulated past
when that happens. A-D retain their cumulative states between targets.
"""

from __future__ import annotations

import random
from bisect import insort
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Iterator

from experiments.reset_protocol import Interaction
from experiments.window_scorer import _posterior
from src.knowledge.estimator import BKTParameters


MODES = ("A", "B", "C", "D", "E")
COLD_PREFIX = 200
SEED = 20261128
REGULAR = MODES[:-1]


@dataclass(frozen=True, slots=True)
class _Observation:
    serial: int
    position: int
    kc: int
    answer: int
    key: tuple


@dataclass(slots=True)
class _KCState:
    count: int = 0
    c_first: int = 0
    d_first: int = 0
    recent: deque[int] = field(default_factory=lambda: deque(maxlen=2))
    reference: int | None = None
    states: dict[str, float] = field(default_factory=dict)
    jumps: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fresh(cls, initial: float) -> "_KCState":
        return cls(states={mode: initial for mode in REGULAR},
                   jumps={mode: 0.0 for mode in REGULAR})

    def add(self, answer: int, params: BKTParameters) -> tuple[bool, bool, dict[str, float]]:
        c_trigger = d_trigger = False
        if self.reference is not None:
            if answer == self.reference:
                self.reference = None
        elif len(self.recent) == 2 and self.recent[0] == self.recent[1] and answer != self.recent[1]:
            c_trigger = self.recent[1] == 1
            d_trigger = not c_trigger
            self.reference = self.recent[-1]
            self.c_first += c_trigger
            self.d_first += d_trigger
        self.recent.append(answer)
        self.count += 1
        changes = {}
        for mode in REGULAR:
            if ((mode == "B" and (c_trigger or d_trigger)) or
                    (mode == "C" and c_trigger) or
                    (mode == "D" and d_trigger)):
                changes[mode] = 0.0
                continue
            before = self.states[mode]
            probability = _prediction(before, params)
            after = _posterior(before, probability, answer, params)
            self.states[mode] = after
            jump = abs(after - before)
            self.jumps[mode] += jump
            changes[mode] = jump
        return c_trigger, d_trigger, changes


def _prediction(mastery: float, params: BKTParameters) -> float:
    return mastery * (1 - params.slip) + (1 - mastery) * params.guess


def _replay(observations: Iterable[_Observation], params: BKTParameters,
            *, excluded_key: tuple | None = None,
            selected_serials: set[int] | None = None,
            e_only: bool = False) -> _KCState:
    """Recompute a target-specific leak-excluded or E-masked KC prefix."""
    state = _KCState.fresh(params.initial_mastery)
    if e_only:
        state.states = {"E": params.initial_mastery}
        state.jumps = {"E": 0.0}
    for observation in observations:
        if excluded_key is not None and observation.key == excluded_key:
            continue
        if e_only:
            state.count += 1
            if selected_serials is not None and observation.serial in selected_serials:
                continue
            before = state.states["E"]
            after = _posterior(before, _prediction(before, params), observation.answer, params)
            state.states["E"] = after
            state.jumps["E"] += abs(after - before)
        else:
            state.add(observation.answer, params)
    return state


def score_student(events: Iterable[Interaction], params: BKTParameters,
                  *, modes: tuple[str, ...] = MODES,
                  rng: random.Random | None = None) -> Iterator[dict]:
    """Yield one aligned row per student target using only its preceding history."""
    modes = tuple(modes)
    if not modes or len(set(modes)) != len(modes) or set(modes) - set(MODES):
        raise ValueError("modes must be a nonempty unique subset of A-E")
    if "E" in modes and not {"A", "C"}.issubset(modes):
        raise ValueError("E requires A and C for matched prefix sampling")
    events = list(events)
    if not events:
        return
    uid = events[0].student_id
    if any(event.student_id != uid for event in events):
        raise ValueError("score_student requires exactly one student")
    if rng is None:
        rng = random.Random(SEED + uid)

    histories: dict[int, list[_Observation]] = defaultdict(list)
    by_key: dict[tuple, list[int]] = defaultdict(list)
    observations: list[_Observation] = []
    priority_order: list[tuple[float, int]] = []
    regular: dict[int, _KCState] = {}
    global_c = global_d = total_observations = 0
    global_jumps = {mode: 0.0 for mode in REGULAR}
    selected_default: set[int] = set()
    selected_by_kc: dict[int, set[int]] = {}
    e_states: dict[int, float] = {}
    e_jumps: dict[int, float] = {}
    global_e_jump = 0.0

    def selected_prefix(count: int, excluded_key: tuple | None = None) -> set[int]:
        if count < 0:
            raise AssertionError("negative C trigger count")
        if count == 0:
            return set()
        selected = set()
        for _, serial in priority_order:
            if excluded_key is not None and observations[serial].key == excluded_key:
                continue
            selected.add(serial)
            if len(selected) == count:
                break
        if len(selected) != count:
            raise AssertionError("C trigger count exceeds eligible observations")
        return selected

    def by_kc(selected: set[int]) -> dict[int, set[int]]:
        grouped: dict[int, set[int]] = defaultdict(set)
        for serial in selected:
            item = observations[serial]
            grouped[item.kc].add(item.serial)
        return grouped

    def add_event(position: int) -> None:
        nonlocal global_c, global_d, total_observations
        nonlocal selected_default, selected_by_kc, global_e_jump
        event = events[position]
        for kc in event.kcs:
            serial = len(observations)
            observation = _Observation(serial, position, kc, event.correct, event.key)
            observations.append(observation)
            histories[kc].append(observation)
            by_key[event.key].append(serial)
            insort(priority_order, (rng.random(), serial))
            current = regular.setdefault(kc, _KCState.fresh(params.initial_mastery))
            c_trigger, d_trigger, changes = current.add(event.correct, params)
            global_c += c_trigger
            global_d += d_trigger
            total_observations += 1
            for mode in REGULAR:
                global_jumps[mode] += changes[mode]
        if "E" in modes:
            new_selected = selected_prefix(global_c)
            new_by_kc = by_kc(new_selected)
            affected = set(event.kcs)
            affected.update(observations[serial].kc for serial in selected_default ^ new_selected)
            for kc in affected:
                old_jump = e_jumps.get(kc, 0.0)
                result = _replay(histories[kc], params, e_only=True,
                                 selected_serials=new_by_kc.get(kc, set()))
                e_states[kc] = result.states["E"]
                e_jumps[kc] = result.jumps["E"]
                global_e_jump += result.jumps["E"] - old_jump
            selected_default = new_selected
            selected_by_kc = new_by_kc

    cold_value = _prediction(params.initial_mastery, params)
    for position, target in enumerate(events):
        if position < COLD_PREFIX:
            values = tuple(cold_value for _ in target.kcs)
            probability = sum(values) / len(values)
            yield {"event_id": target.event_id, "student_id": uid,
                   "correct": target.correct, "sequence_position": position,
                   "min_history": 0, "kc_history_counts": tuple(0 for _ in target.kcs),
                   "predictions": {mode: probability for mode in modes},
                   "kc_predictions": {mode: values for mode in modes},
                   "eligible_updates": 0,
                   "deferred": {mode: 0 for mode in modes},
                   "E_selected_count": 0 if "E" in modes else None,
                   "jump_sums": {mode: 0.0 for mode in modes}}
            add_event(position)
            continue

        excluded_key = target.key if by_key.get(target.key) else None
        current: dict[int, _KCState] = {}
        for kc in target.kcs:
            current[kc] = (_replay(histories[kc], params, excluded_key=excluded_key)
                           if excluded_key is not None else
                           regular.get(kc) or _KCState.fresh(params.initial_mastery))
        c_count = global_c
        d_count = global_d
        jumps = dict(global_jumps)
        if excluded_key is not None:
            for kc, filtered in current.items():
                original = regular[kc]
                c_count += filtered.c_first - original.c_first
                d_count += filtered.d_first - original.d_first
                for mode in REGULAR:
                    jumps[mode] += filtered.jumps[mode] - original.jumps[mode]
        eligible = total_observations - (len(by_key[target.key]) if excluded_key is not None else 0)
        if not 0 <= c_count <= eligible:
            raise AssertionError("C count exceeds available student history")

        e_current = {}
        e_selected_count = None
        if "E" in modes:
            if excluded_key is None:
                e_current = {kc: e_states.get(kc, params.initial_mastery) for kc in target.kcs}
                jumps["E"] = global_e_jump
                e_selected_count = len(selected_default)
            else:
                filtered_selected = selected_prefix(c_count, excluded_key)
                e_selected_count = len(filtered_selected)
                filtered_by_kc = by_kc(filtered_selected)
                affected = set(target.kcs)
                affected.update(observations[serial].kc
                                for serial in selected_default ^ filtered_selected)
                e_jump = global_e_jump
                for kc in affected:
                    result = _replay(histories[kc], params, excluded_key=excluded_key,
                                     e_only=True,
                                     selected_serials=filtered_by_kc.get(kc, set()))
                    e_jump += result.jumps["E"] - e_jumps.get(kc, 0.0)
                    if kc in target.kcs:
                        e_current[kc] = result.states["E"]
                jumps["E"] = e_jump

        kc_predictions = {}
        predictions = {}
        for mode in modes:
            values = tuple(_prediction(e_current[kc] if mode == "E" else
                                       current[kc].states[mode], params)
                           for kc in target.kcs)
            kc_predictions[mode] = values
            predictions[mode] = sum(values) / len(values)
        counts = tuple(current[kc].count for kc in target.kcs)
        deferred = {"A": 0, "B": c_count + d_count, "C": c_count,
                    "D": d_count, "E": c_count}
        yield {"event_id": target.event_id, "student_id": uid,
               "correct": target.correct, "sequence_position": position,
               "min_history": min(counts), "kc_history_counts": counts,
               "predictions": predictions, "kc_predictions": kc_predictions,
               "eligible_updates": eligible,
               "deferred": {mode: deferred[mode] for mode in modes},
               "E_selected_count": e_selected_count,
               "jump_sums": {mode: jumps[mode] for mode in modes}}
        add_event(position)
