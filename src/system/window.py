"""Read-only capped state for a single student's effective event sequence."""

from collections.abc import Iterable, Mapping, Sequence

from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.data.learning_event import LearningEvent
from src.knowledge.estimator import BKTParameters, update


def _key(event: LearningEvent) -> tuple[int, tuple[int, ...], int]:
    # The leakage check preserves KC order and never compares answers.
    return event.question_id, event.knowledge_point_ids, event.timestamp_ms


def capped_states(
    events: Sequence[LearningEvent],
    params: BKTParameters,
    priors: Mapping[int, float],
    *,
    kc_ids: Iterable[int] | None = None,
    position: int | None = None,
    student_id: int | None = None,
) -> dict[int, KnowledgeState]:
    """Get pre-target states at a zero-based effective position, or END.

    The caller supplies source-order events after corrections and revocations.
    Pass the original KC universe to keep skills whose final event was revoked,
    and the student ID if no events remain. END has no leakage key.
    """
    if position is None:
        position = len(events)
    if type(position) is not int or not 0 <= position <= len(events):
        raise ValueError("position must identify an effective target or END")
    if student_id is None and events:
        student_id = events[0].student_id
    if student_id is not None and (type(student_id) is not int or student_id < 0):
        raise ValueError("student_id must be a nonnegative integer")

    observed = set()
    seen = set()
    for event in events:
        if event.student_id != student_id:
            raise ValueError("mixed student histories are forbidden")
        if event.event_id in seen:
            raise ValueError(f"duplicate event ID: {event.event_id}")
        seen.add(event.event_id)
        observed.update(event.knowledge_point_ids)
    universe = observed if kc_ids is None else set(kc_ids)
    if any(type(kc) is not int or kc < 0 for kc in universe) or not observed <= universe:
        raise ValueError("kc_ids must be nonnegative integers covering all observed KCs")
    if student_id is None:
        if universe:
            raise ValueError("student_id is required for priors with an empty history")
        return {}

    states = {
        kc: KnowledgeState(student_id, kc, priors.get(kc, params.initial_mastery))
        for kc in sorted(universe)
    }
    if position < 200:
        return states

    target = _key(events[position]) if position < len(events) else None
    for event in events[position - 199:position]:
        if target is not None and _key(event) == target:
            continue
        for observation in KCObservation.from_learning_event(event):
            kc = observation.knowledge_point_id
            states[kc] = update(observation, states[kc], params).state
    return states
