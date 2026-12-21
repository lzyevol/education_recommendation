"""Window-local, per-KC replay for the frozen WO-09 groups.

The first 200 interactions of each student are structural cold-start targets.
Every later target uses only the preceding 199 interactions.  Replays are
cached per KC as the window slides; removing or adding an interaction only
invalidates the KCs on that interaction.  A matching target key is excluded
before the raw-answer rule or BKT state sees that historical observation.
"""

from __future__ import annotations

import random
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable, Iterator

from experiments.reset_protocol import Interaction
from experiments.window_scorer import _posterior
from src.knowledge.estimator import BKTParameters


MODES = ("A", "B", "C", "D", "E")
WINDOW_HISTORY = 199
COLD_PREFIX = 200


@dataclass(frozen=True)
class _KCReplay:
    count: int
    c_first: int
    d_first: int
    states: dict[str, float]
    jumps: dict[str, float]


def _replay_kc(observations: Iterable[tuple[int, int, tuple]],
               params: BKTParameters, modes: tuple[str, ...],
               *, excluded_key: tuple | None = None,
               random_deferred: set[int] | None = None) -> _KCReplay:
    """Replay one KC from its prior, using raw answers for all rule phases."""
    regular = tuple(mode for mode in modes if mode != "E")
    states = {mode: params.initial_mastery for mode in regular}
    jumps = {mode: 0.0 for mode in regular}
    if "E" in modes:
        states["E"] = params.initial_mastery
        jumps["E"] = 0.0
    track_phases = any(mode in modes for mode in ("B", "C", "D"))
    recent: deque[int] = deque(maxlen=2)
    reference: int | None = None
    count = c_first = d_first = 0
    for position, answer, key in observations:
        if key == excluded_key:
            continue
        count += 1
        c_trigger = d_trigger = False
        if track_phases:
            if reference is not None:
                if answer == reference:
                    reference = None
            elif len(recent) == 2 and recent[0] == recent[1] and answer != recent[1]:
                c_trigger = recent[1] == 1
                d_trigger = not c_trigger
                reference = recent[-1]
                c_first += c_trigger
                d_first += d_trigger
            recent.append(answer)
        for mode in modes:
            if ((mode == "B" and (c_trigger or d_trigger)) or
                    (mode == "C" and c_trigger) or
                    (mode == "D" and d_trigger) or
                    (mode == "E" and random_deferred is not None and
                     position in random_deferred)):
                continue
            before = states[mode]
            probability = before * (1 - params.slip) + (1 - before) * params.guess
            after = _posterior(before, probability, answer, params)
            states[mode] = after
            jumps[mode] += abs(after - before)
    return _KCReplay(count, c_first, d_first, states, jumps)


def _prediction(mastery: float, params: BKTParameters) -> float:
    return mastery * (1 - params.slip) + (1 - mastery) * params.guess


def score_student(events: Iterable[Interaction], params: BKTParameters,
                  *, modes: tuple[str, ...] = ("A",),
                  rng: random.Random | None = None) -> Iterator[dict]:
    """Yield one aligned prediction row per student interaction.

    ``rng`` is used only for E, which samples exactly C's deferred count
    uniformly without replacement from the current window's eligible KC
    observations.  The caller owns the seeded RNG so its stream can continue
    across students.
    """
    modes = tuple(modes)
    if not modes or len(set(modes)) != len(modes) or set(modes) - set(MODES):
        raise ValueError("modes must be a nonempty unique subset of A-E")
    if "E" in modes and not {"A", "C"}.issubset(modes):
        raise ValueError("E requires A and C for its matched replay")
    if "E" in modes and rng is None:
        rng = random.Random(20261128)

    events = list(events)
    if not events:
        return
    uid = events[0].student_id
    if any(event.student_id != uid for event in events):
        raise ValueError("score_student requires exactly one student")

    histories: dict[int, deque[tuple[int, int, tuple]]] = defaultdict(deque)
    cached: dict[int, _KCReplay] = {}
    # Flat, contiguous serial IDs make E's sampled ranks map to observations
    # without rebuilding a 199-interaction window for every target.
    flat: deque[tuple[int, int, int, tuple]] = deque()
    by_key: dict[tuple, deque[int]] = defaultdict(deque)
    next_serial = 0
    global_c = global_d = global_n = 0
    global_jump = {mode: 0.0 for mode in modes if mode != "E"}

    def add_event(position: int) -> None:
        nonlocal next_serial, global_n
        event = events[position]
        for kc in event.kcs:
            histories[kc].append((position, event.correct, event.key))
            flat.append((next_serial, position, kc, event.key))
            by_key[event.key].append(next_serial)
            next_serial += 1
            global_n += 1

    def remove_event(position: int) -> None:
        nonlocal global_n
        event = events[position]
        for kc in event.kcs:
            old_pos, _, _ = histories[kc].popleft()
            if old_pos != position:
                raise AssertionError("window KC history out of order")
            serial, flat_pos, flat_kc, _ = flat.popleft()
            if flat_pos != position or flat_kc != kc:
                raise AssertionError("window observation order changed")
            key_serial = by_key[event.key].popleft()
            if serial != key_serial:
                raise AssertionError("window key index out of order")
            if not by_key[event.key]:
                del by_key[event.key]
            global_n -= 1

    def refresh(kcs: set[int]) -> None:
        nonlocal global_c, global_d
        for kc in kcs:
            prior = cached.get(kc)
            if prior is not None:
                global_c -= prior.c_first
                global_d -= prior.d_first
                for mode in global_jump:
                    global_jump[mode] -= prior.jumps[mode]
            current = _replay_kc(histories[kc], params,
                                 tuple(mode for mode in modes if mode != "E"))
            cached[kc] = current
            global_c += current.c_first
            global_d += current.d_first
            for mode in global_jump:
                global_jump[mode] += current.jumps[mode]

    def sampled_by_kc(count: int, excluded_serials: deque[int]) -> dict[int, set[int]]:
        if not count:
            return {}
        available = global_n - len(excluded_serials)
        if not 0 <= count <= available:
            raise AssertionError("C count exceeds eligible observations")
        first_serial = flat[0][0]
        excluded_offsets = [serial - first_serial for serial in excluded_serials]
        selected: dict[int, set[int]] = defaultdict(set)
        for rank in rng.sample(range(available), count):
            offset = rank
            for excluded in excluded_offsets:
                if excluded <= offset:
                    offset += 1
                else:
                    break
            _, position, kc, _ = flat[offset]
            selected[kc].add(position)
        return selected

    cold_value = _prediction(params.initial_mastery, params)
    for position, target in enumerate(events):
        if position < COLD_PREFIX:
            values = tuple(cold_value for _ in target.kcs)
            prediction = sum(values) / len(values)
            yield {
                "event_id": target.event_id, "student_id": uid,
                "correct": target.correct, "sequence_position": position,
                "min_history": 0,
                "kc_history_counts": tuple(0 for _ in target.kcs),
                "predictions": {mode: prediction for mode in modes},
                "kc_predictions": {mode: values for mode in modes},
                "eligible_updates": 0,
                "deferred": {mode: 0 for mode in modes},
                "jump_sums": {mode: 0.0 for mode in modes},
            }
            continue

        if position == COLD_PREFIX:
            for prior_position in range(1, COLD_PREFIX):
                add_event(prior_position)
            refresh(set(histories))
        else:
            leaving = position - COLD_PREFIX + 0
            entering = position - 1
            changed = set(events[leaving].kcs) | set(events[entering].kcs)
            remove_event(leaving)
            add_event(entering)
            refresh(changed)

        excluded_serials = by_key.get(target.key, deque())
        excluded_count = len(excluded_serials)
        current_kc: dict[int, _KCReplay] = {}
        for kc in target.kcs:
            current_kc[kc] = (_replay_kc(histories[kc], params,
                                        tuple(mode for mode in modes if mode != "E"),
                                        excluded_key=target.key)
                              if excluded_count else cached.get(kc) or
                              _replay_kc((), params,
                                         tuple(mode for mode in modes if mode != "E")))
        available = global_n - excluded_count
        c_count = global_c
        d_count = global_d
        jumps = dict(global_jump)
        if excluded_count:
            for kc, current in current_kc.items():
                old = cached[kc]
                c_count += current.c_first - old.c_first
                d_count += current.d_first - old.d_first
                for mode in global_jump:
                    jumps[mode] += current.jumps[mode] - old.jumps[mode]

        if "E" in modes:
            deferred_e = sampled_by_kc(c_count, excluded_serials)
            # E shares A's replay wherever random sampling selected no
            # observation for this KC.  Only selected KCs need another replay.
            e_jumps = jumps["A"]
            e_kc = {}
            for kc, selected in deferred_e.items():
                base = current_kc.get(kc)
                if base is None:
                    base = (_replay_kc(histories[kc], params, ("A",),
                                       excluded_key=target.key)
                            if excluded_count else cached[kc])
                e_result = _replay_kc(histories[kc], params, ("E",),
                                      excluded_key=target.key,
                                      random_deferred=selected)
                e_jumps += e_result.jumps["E"] - base.jumps["A"]
                e_kc[kc] = e_result
            jumps["E"] = e_jumps
        else:
            e_kc = {}

        kc_values = {}
        predictions = {}
        for mode in modes:
            values = tuple(_prediction(
                (e_kc[kc].states["E"] if kc in e_kc else current_kc[kc].states["A"])
                if mode == "E" else current_kc[kc].states[mode], params)
                for kc in target.kcs)
            kc_values[mode] = values
            predictions[mode] = sum(values) / len(values)
        counts = tuple(current_kc[kc].count for kc in target.kcs)
        deferred = {"A": 0, "B": c_count + d_count,
                    "C": c_count, "D": d_count, "E": c_count}
        yield {
            "event_id": target.event_id, "student_id": uid,
            "correct": target.correct, "sequence_position": position,
            "min_history": min(counts), "kc_history_counts": counts,
            "predictions": predictions, "kc_predictions": kc_values,
            "eligible_updates": available,
            "deferred": {mode: deferred[mode] for mode in modes},
            "jump_sums": jumps,
        }
