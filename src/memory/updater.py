"""Versioned KC and whole-event corrections with recorded-weight replay.

The old memory log is immutable.  A correction computes all affected KC
timelines first, then appends one ``decision='correct'`` version through the
existing memory commit mechanism.  The original rule decisions are never run
again.  See PROTOCOL_CORRECTION.md for the frozen limitations and gates.
"""

from __future__ import annotations

import hashlib
from copy import copy
from dataclasses import dataclass, replace
from typing import Mapping

from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.data.learner_memory import LearnerMemory, MemoryUpdate
from src.data.learning_event import LearningEvent
from src.knowledge.estimator import BKTParameters, predict_correct, update
from src.memory.trace import iter_correction_records, locate_evidence, trace_correction_chain


KINDS = ("answer", "duplicate", "timestamp", "alias")


@dataclass(frozen=True, slots=True)
class EvidenceCorrection:
    """Requested replacement for one KC evidence; reason is audit metadata."""

    kind: str
    value: int | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unsupported correction kind: {self.kind}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("correction reason must be nonempty")
        if self.kind == "answer" and (type(self.value) is not int or self.value not in (0, 1)):
            raise ValueError("answer correction requires new 0/1 value")
        if self.kind == "timestamp" and (type(self.value) is not int or self.value <= 0):
            raise ValueError("timestamp correction requires a positive integer")
        if self.kind in ("duplicate", "alias") and self.value is not None:
            raise ValueError(f"{self.kind} correction takes no numeric value")


@dataclass(frozen=True, slots=True)
class PhysicalEvidence:
    """Sealed source-side record for a falsely folded, absent physical event."""

    event: LearningEvent
    knowledge_point_id: int
    recorded_weight: int
    after_event_id: str | None

    def __post_init__(self) -> None:
        if self.knowledge_point_id not in self.event.knowledge_point_ids:
            raise ValueError("physical evidence KC is absent from its event")
        if type(self.recorded_weight) is not int or self.recorded_weight not in (0, 1):
            raise ValueError("physical evidence requires sealed 0/1 weight")
        if self.after_event_id is not None and (
                not isinstance(self.after_event_id, str) or not self.after_event_id or
                self.after_event_id == self.event.event_id):
            raise ValueError("invalid predecessor event ID")

    @property
    def observation(self) -> KCObservation:
        return next(observation for observation in KCObservation.from_learning_event(self.event)
                    if observation.knowledge_point_id == self.knowledge_point_id)


@dataclass(frozen=True, slots=True)
class ReplayEntry:
    """One source observation in the recomputed KC suffix."""

    source_version: int | None
    event_id: str
    evidence_id: str
    recorded_weight: int
    original_observation: KCObservation | None
    effective_observation: KCObservation | None
    prior_state: KnowledgeState
    predicted_correct: float
    next_state: KnowledgeState


@dataclass(frozen=True, kw_only=True)
class CorrectionUpdate(MemoryUpdate):
    """A correction version; ``next_states`` contains only the affected KC."""

    target_evidence_id: str
    target_knowledge_point_id: int
    correction: EvidenceCorrection
    content_key: tuple
    source_evidence: PhysicalEvidence | None
    replay: tuple[ReplayEntry, ...]


@dataclass(frozen=True, kw_only=True)
class EventCorrectionUpdate(MemoryUpdate):
    """One event correction version containing every original KC replay chain.

    Child records describe the same committed version, rather than additional
    versions.  Their original source observations and recorded weights remain
    available to the single-evidence API and read-only trace helpers.
    """

    target_event_id: str
    correction: EvidenceCorrection
    content_key: tuple
    kc_corrections: tuple[CorrectionUpdate, ...]

    @property
    def target_evidence_ids(self) -> tuple[str, ...]:
        return tuple(item.target_evidence_id for item in self.kc_corrections)

    @property
    def replay_chains(self) -> dict[int, tuple[ReplayEntry, ...]]:
        return {item.target_knowledge_point_id: item.replay
                for item in self.kc_corrections}


@dataclass(frozen=True, slots=True)
class _TimelineItem:
    order: tuple
    source_version: int | None
    event_id: str
    observation: KCObservation
    weight: int

    @property
    def evidence_id(self) -> str:
        return self.observation.evidence_id


def _original_timeline(memory: LearnerMemory, kc: int) -> list[_TimelineItem]:
    timeline = []
    for record in memory.get_history():
        if record.decision == "correct":
            continue
        if record.kc_decisions:
            candidates = ((item.observation, item.evidence.weight)
                          for item in record.kc_decisions)
        elif record.steps:
            candidates = ((step.observation, 1) for step in record.steps)
        elif record.decision == "defer":
            candidates = ((observation, 0) for observation in
                          KCObservation.from_learning_event(record.event))
        else:
            candidates = ()
        for observation, weight in candidates:
            if observation.knowledge_point_id == kc:
                timeline.append(_TimelineItem(
                    (record.version, 0, observation.source_row,
                     observation.position, observation.evidence_id),
                    record.version, record.event.event_id, observation, weight))
    return timeline


def _anchor_version(memory: LearnerMemory, source: PhysicalEvidence) -> int:
    if source.event.student_id != memory.student_id:
        raise ValueError("physical evidence belongs to another student")
    if source.event.event_id in memory.evidence_records:
        raise ValueError("restored alias event was already committed")
    if source.after_event_id is None:
        return 0
    anchor = memory.evidence_records.get(source.after_event_id)
    if anchor is None or anchor.decision == "correct":
        raise ValueError("alias predecessor must be a committed original event")
    return anchor.version


def _content_key(evidence_id: str, correction: EvidenceCorrection,
                 source: PhysicalEvidence | None) -> tuple:
    # Human wording may change, while the requested state change stays the same.
    return (evidence_id, correction.kind, correction.value,
            source if correction.kind == "alias" else None)


def _effective_observation(item: _TimelineItem,
                           overlay: CorrectionUpdate | tuple[EvidenceCorrection, PhysicalEvidence | None]
                           | None) -> KCObservation | None:
    if overlay is None:
        return item.observation
    correction = overlay.correction if isinstance(overlay, CorrectionUpdate) else overlay[0]
    if correction.kind == "answer":
        return replace(item.observation, correct=correction.value)
    if correction.kind == "timestamp":
        return replace(item.observation, timestamp_ms=correction.value)
    if correction.kind == "duplicate":
        return None
    return item.observation  # Alias restoration adds this item to the timeline.


def _prepare_replay(memory: LearnerMemory, kc: int, evidence_id: str,
                    correction: EvidenceCorrection, source: PhysicalEvidence | None,
                    params: BKTParameters) -> tuple[KnowledgeState, tuple[ReplayEntry, ...]]:
    active: dict[str, CorrectionUpdate] = {}
    for record in iter_correction_records(memory):
        if not isinstance(record, CorrectionUpdate):
            raise ValueError("unknown correction record type in memory history")
        if record.target_knowledge_point_id == kc:
            if record.target_evidence_id in active:
                raise ValueError("multiple active corrections for one evidence")
            active[record.target_evidence_id] = record

    timeline = _original_timeline(memory, kc)
    original_ids = {item.evidence_id for item in timeline}
    if len(original_ids) != len(timeline):
        raise ValueError("ambiguous KC evidence ID in original history")
    for record in active.values():
        if record.correction.kind != "alias":
            continue
        physical = record.source_evidence
        if physical is None:
            raise ValueError("restored alias has no sealed physical evidence")
        anchor_version = _anchor_version(memory, physical)
        observation = physical.observation
        timeline.append(_TimelineItem(
            (anchor_version, 1, observation.source_row,
             observation.position, observation.evidence_id),
            None, physical.event.event_id, observation, physical.recorded_weight))
    if correction.kind == "alias":
        if source is None:
            raise ValueError("alias correction requires sealed physical evidence")
        anchor_version = _anchor_version(memory, source)
        observation = source.observation
        timeline.append(_TimelineItem(
            (anchor_version, 1, observation.source_row,
             observation.position, observation.evidence_id),
            None, source.event.event_id, observation, source.recorded_weight))
    timeline.sort(key=lambda item: item.order)
    ids = [item.evidence_id for item in timeline]
    if len(set(ids)) != len(ids):
        raise ValueError("ambiguous KC evidence ID after alias insertion")
    if evidence_id not in ids:
        raise KeyError(evidence_id)
    start = ids.index(evidence_id)
    state = KnowledgeState(memory.student_id, kc, memory.initial_mastery(kc, params))
    replay = []
    for index, item in enumerate(timeline):
        overlay = (correction, source) if item.evidence_id == evidence_id else active.get(item.evidence_id)
        effective = _effective_observation(item, overlay)
        before = state
        predicted = predict_correct(before, params)
        if effective is not None and item.weight == 1:
            state = update(effective, before, params).state
        if index >= start:
            replay.append(ReplayEntry(
                item.source_version, item.event_id, item.evidence_id, item.weight,
                item.observation if item.source_version is not None else None,
                effective, before, predicted, state))
    return state, tuple(replay)


def correct_evidence(memory: LearnerMemory, evidence_id: str,
                     correction: EvidenceCorrection, params: BKTParameters,
                     *, physical_ledger: Mapping[str, PhysicalEvidence] | None = None,
                     ) -> CorrectionUpdate:
    """Append one atomic correction version after replaying recorded weights.

    The caller supplies a sealed physical ledger only when restoring an event
    that a false alias fold omitted from memory.  No evaluator is called.
    """
    if not isinstance(memory, LearnerMemory) or not isinstance(params, BKTParameters):
        raise TypeError("memory and params must use the existing memory/BKT types")
    if not isinstance(correction, EvidenceCorrection):
        raise TypeError("correction must be EvidenceCorrection")
    if not isinstance(evidence_id, str) or not evidence_id:
        raise ValueError("evidence_id must be nonempty")

    source = None
    if correction.kind == "alias":
        if physical_ledger is None or evidence_id not in physical_ledger:
            raise KeyError("missing sealed physical evidence for alias restoration")
        source = physical_ledger[evidence_id]
        if not isinstance(source, PhysicalEvidence) or source.observation.evidence_id != evidence_id:
            raise ValueError("alias ledger key or record does not match evidence_id")
        if source.event.student_id != memory.student_id:
            raise ValueError("alias source belongs to another student")
        try:
            locate_evidence(memory, evidence_id)
        except KeyError:
            pass
        else:
            raise ValueError("alias evidence is already in memory")
        target_event = source.event
        kc = source.knowledge_point_id
    else:
        location = locate_evidence(memory, evidence_id)
        target_event = location.record.event
        kc = location.observation.knowledge_point_id
        if correction.kind == "answer" and correction.value == location.observation.correct:
            raise ValueError("answer correction does not change the recorded answer")
        if correction.kind == "timestamp" and correction.value == location.observation.timestamp_ms:
            raise ValueError("timestamp correction does not change the recorded time")

    key = _content_key(evidence_id, correction, source)
    existing = trace_correction_chain(memory, evidence_id)
    if existing:
        if len(existing) == 1 and isinstance(existing[0], CorrectionUpdate) and existing[0].content_key == key:
            return existing[0]
        raise ValueError("evidence already has a different effective correction")

    final_state, replay = _prepare_replay(memory, kc, evidence_id, correction, source, params)
    if not replay or replay[0].evidence_id != evidence_id:
        raise AssertionError("correction replay does not start at target evidence")
    correction_id = (f"correction:{memory.student_id}:" +
                     hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:24])
    if correction_id in memory.evidence_records:
        raise ValueError("correction event ID collision")
    record = CorrectionUpdate(
        version=memory.memory_version + 1, decision="correct",
        event=replace(target_event, event_id=correction_id),
        reason=correction.reason,
        previous_states=(memory.get_state(kc),), next_states=(final_state,),
        steps=(), kc_decisions=(),
        target_evidence_id=evidence_id, target_knowledge_point_id=kc,
        correction=correction, content_key=key, source_evidence=source,
        replay=replay)
    # Every fallible validation/update happened above.  Publish one complete
    # version and its target-KC state; all old version records remain untouched.
    memory._commit(record)
    memory.knowledge_states[kc] = final_state
    return record


def _event_alias_sources(event_id: str, ledger: Mapping[str, PhysicalEvidence] | None,
                         ) -> dict[str, PhysicalEvidence]:
    """Select one complete physical event in canonical KC order."""
    sources = {}
    for evidence_id, item in (ledger or {}).items():
        if not isinstance(item, PhysicalEvidence):
            raise ValueError("alias ledger must contain sealed physical evidence")
        if item.event.event_id != event_id:
            continue
        if evidence_id != item.observation.evidence_id:
            raise ValueError("alias ledger key does not match the sealed observation")
        sources[evidence_id] = item
    if not sources:
        raise KeyError("missing sealed physical event for alias restoration")
    first = next(iter(sources.values()))
    if any(item.event != first.event or item.after_event_id != first.after_event_id
           for item in sources.values()):
        raise ValueError("alias records must share one physical event and predecessor")
    observations = KCObservation.from_learning_event(first.event)
    if len(sources) != len(observations):
        raise KeyError("alias restoration requires sealed evidence for every KC")
    return {obs.evidence_id: sources[obs.evidence_id] for obs in observations}


def correct_event(memory: LearnerMemory, event_id: str,
                  correction: EvidenceCorrection, params: BKTParameters,
                  *, physical_ledger: Mapping[str, PhysicalEvidence] | None = None,
                  ) -> EventCorrectionUpdate:
    """Apply one correction to every KC of an event in one atomic version.

    Answer and time edits change all original observations, and duplicate
    revocation removes them. Alias restoration requires sealed evidence for
    every KC of the omitted physical event. Computation delegates to
    ``correct_evidence`` on isolated containers.  Old versions and original
    evidence are immutable, and a repeated content request is idempotent.
    This API retains cumulative recorded-weight replay semantics; any capped
    historical views must be maintained separately by their existing engine.
    """
    if not isinstance(memory, LearnerMemory) or not isinstance(params, BKTParameters):
        raise TypeError("memory and params must use the existing memory/BKT types")
    if not isinstance(correction, EvidenceCorrection):
        raise TypeError("correction must be EvidenceCorrection")
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("event_id must be nonempty")
    original = memory.evidence_records.get(event_id)
    key = (event_id, correction.kind, correction.value)
    sources = None
    if correction.kind == "alias":
        if original is not None:
            raise ValueError("restored alias event was already committed")
        sources = _event_alias_sources(event_id, physical_ledger)
        target = next(iter(sources.values())).event
        key += (tuple(sources.values()),)
    else:
        if original is None:
            raise KeyError(event_id)
        if original.decision == "correct":
            raise ValueError("event correction requires an original learning event")
        target = original.event

    existing = tuple(record for record in memory.get_history()
                     if isinstance(record, EventCorrectionUpdate)
                     and record.target_event_id == event_id)
    if existing:
        if len(existing) == 1 and existing[0].content_key == key:
            return existing[0]
        raise ValueError("event already has a different effective correction")

    if sources and any(record.source_evidence is not None and
                       record.source_evidence.event.event_id == event_id
                       for record in iter_correction_records(memory)):
        raise ValueError("physical event already has a KC alias correction")

    observations = KCObservation.from_learning_event(target)
    # Pre-existing per-KC corrections must not silently become an event-level
    # change; the original primitive remains available for that separate path.
    for observation in observations:
        if original is not None and locate_evidence(memory, observation.evidence_id).record is not original:
            raise ValueError("event evidence does not identify its original record")
        if trace_correction_chain(memory, observation.evidence_id):
            raise ValueError("event evidence already has an effective correction")

    staged = copy(memory)
    staged.knowledge_states = dict(memory.knowledge_states)
    staged.evidence_records = dict(memory.evidence_records)
    staged.update_history = list(memory.update_history)
    staged.conflict_records = list(memory.conflict_records)
    children = tuple(correct_evidence(staged, observation.evidence_id, correction, params,
                                      physical_ledger=sources)
                     for observation in observations)

    version = memory.memory_version + 1
    correction_id = (f"event-correction:{memory.student_id}:" +
                     hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:24])
    if correction_id in memory.evidence_records:
        raise ValueError("correction event ID collision")
    committed_event = replace(target, event_id=correction_id)
    children = tuple(replace(child, version=version, event=committed_event)
                     for child in children)
    final_states = tuple(child.next_states[0] for child in children)
    record = EventCorrectionUpdate(
        version=version, decision="correct", event=committed_event,
        reason=correction.reason,
        previous_states=tuple(memory.get_state(observation.knowledge_point_id)
                              for observation in observations),
        next_states=final_states, steps=(), kc_decisions=(),
        target_event_id=event_id, correction=correction, content_key=key,
        kc_corrections=children)
    # No state, version, evidence or trace is published until every KC succeeds.
    memory._commit(record)
    memory.knowledge_states.update(
        (state.knowledge_point_id, state) for state in final_states)
    return record


__all__ = ("EvidenceCorrection", "PhysicalEvidence", "ReplayEntry",
           "CorrectionUpdate", "EventCorrectionUpdate", "correct_evidence", "correct_event")
