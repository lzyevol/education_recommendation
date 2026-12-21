"""Read-only location and correction-chain queries for KC evidence.

Original memory records remain immutable after a correction.  These helpers
scan the version log rather than treating a correction as another observation.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import ceil, isfinite, log
from typing import TYPE_CHECKING, Iterable

from src.data.kc_observation import KCObservation
from src.data.learner_memory import LearnerMemory, MemoryUpdate
from src.data.learning_event import LearningEvent

if TYPE_CHECKING:
    from src.memory.updater import EventCorrectionUpdate


@dataclass(frozen=True, slots=True)
class EvidenceLocation:
    """The unique original version and recorded weight of one KC observation."""

    record: MemoryUpdate
    observation: KCObservation
    weight: int
    version: int


def locate_evidence(memory: LearnerMemory, evidence_id: str) -> EvidenceLocation:
    """Find an original KC observation, raising on absence or ambiguity.

    ``process_decisions`` already stores each KC observation and its decision.
    The older ``process_event`` and ``defer_event`` paths imply weights one and
    zero respectively.  A correction version is not a learning observation.
    """
    if not isinstance(evidence_id, str) or not evidence_id:
        raise ValueError("evidence_id must be a nonempty string")

    found: EvidenceLocation | None = None
    for record in memory.get_history():
        if record.decision == "correct":
            continue
        if record.kc_decisions:
            observations = (
                (item.observation, item.evidence.weight)
                for item in record.kc_decisions
            )
        elif record.steps:
            observations = ((step.observation, 1) for step in record.steps)
        elif record.decision == "defer":
            observations = (
                (observation, 0)
                for observation in KCObservation.from_learning_event(record.event)
            )
        else:
            observations = ()

        for observation, weight in observations:
            if observation.evidence_id != evidence_id:
                continue
            if found is not None:
                raise ValueError(f"ambiguous evidence_id: {evidence_id}")
            found = EvidenceLocation(record, observation, weight, record.version)

    if found is None:
        raise KeyError(evidence_id)
    return found


def trace_event_version(memory: LearnerMemory, version: int) -> EventCorrectionUpdate:
    """Look up a single event correction including all per-KC replay chains."""
    from src.memory.updater import EventCorrectionUpdate

    if type(version) is not int or not 1 <= version <= memory.memory_version:
        raise ValueError("version must be an existing positive memory version")
    record = memory.get_history()[version - 1]
    if not isinstance(record, EventCorrectionUpdate) or record.version != version:
        raise ValueError("version does not identify an event correction")
    return record


def iter_correction_records(memory: LearnerMemory) -> Iterable[MemoryUpdate]:
    """Yield per-KC records, including children of one event-level version."""
    for record in memory.get_history():
        if record.decision != "correct":
            continue
        children = getattr(record, "kc_corrections", None)
        if children is None:
            yield record
        else:
            yield from children


def trace_correction_chain(
    memory: LearnerMemory, evidence_id: str,
) -> tuple[MemoryUpdate, ...]:
    """Return correction versions for one original evidence ID, in order."""
    if not isinstance(evidence_id, str) or not evidence_id:
        raise ValueError("evidence_id must be a nonempty string")
    return tuple(
        record for record in iter_correction_records(memory)
        if getattr(record, "target_evidence_id", None) == evidence_id
    )


def trace_evidence_chain(
    memory: LearnerMemory, evidence_id: str,
) -> tuple[EvidenceLocation | None, tuple[MemoryUpdate, ...]]:
    """Pair original evidence, if committed, with its correction versions.

    A falsely folded physical alias was never committed as learning evidence;
    its restored source is held in the correction record instead.
    """
    chain = trace_correction_chain(memory, evidence_id)
    try:
        original = locate_evidence(memory, evidence_id)
    except KeyError:
        if not chain or getattr(getattr(chain[0], "correction", None), "kind", None) != "alias":
            raise
        original = None
    return original, chain


MIN_ANSWER_HISTORY = 5
CALIBRATION_QUANTILE = 0.99


@dataclass(frozen=True, slots=True)
class EvidenceSurprise:
    evidence_id: str
    knowledge_point_id: int
    prior_count: int
    prior_correct_probability: float
    surprise: float | None
    answer_alert: bool


@dataclass(frozen=True, slots=True)
class EvidenceAudit:
    event_id: str
    student_id: int
    structural_flags: tuple[str, ...]
    valid_alias: bool
    scores: tuple[EvidenceSurprise, ...]


@dataclass(frozen=True, slots=True)
class SurpriseCalibration:
    threshold: float
    observation_count: int
    alert_count: int
    empirical_alert_rate: float


def same_boundary_alias(left: LearningEvent, right: LearningEvent) -> bool:
    """Validate a claimed adjacent-window fold using only arrived events."""
    return (left.student_id == right.student_id and
            left.source_file == right.source_file and
            left.window_index is not None and
            right.window_index == left.window_index + 1 and
            left.source_row != right.source_row and right.position == 0 and
            (left.question_id, left.correct, left.timestamp_ms) ==
            (right.question_id, right.correct, right.timestamp_ms) and
            set(left.knowledge_point_ids) == set(right.knowledge_point_ids))


def calibrate_surprise(scores: Iterable[float]) -> SurpriseCalibration:
    """Nearest-rank 99th percentile; strict exceedance handles ties."""
    ordered = sorted(float(score) for score in scores)
    if not ordered or any(not isfinite(score) or score < 0 for score in ordered):
        raise ValueError("calibration needs finite, nonnegative surprise scores")
    threshold = ordered[ceil(CALIBRATION_QUANTILE * len(ordered)) - 1]
    alarms = len(ordered) - bisect_right(ordered, threshold)
    return SurpriseCalibration(threshold, len(ordered), alarms, alarms / len(ordered))


def surprise_percentile(score: float, sorted_calibration_scores: list[float]) -> float:
    """Empirical inclusive rank of one injected surprise in clean calibration."""
    if not sorted_calibration_scores or not isfinite(score):
        raise ValueError("nonempty sorted calibration and finite score required")
    return bisect_right(sorted_calibration_scores, score) / len(sorted_calibration_scores)


class EvidenceDetector:
    """Student-local arrival-time structural and answer anomaly detector.

    ``alias_of`` is the *claimed* predecessor of a folded physical event.
    Valid folded aliases do not become another logical evidence observation.
    The answer score uses raw, earlier KC answers and never the current answer
    as a prior.  No future event or prediction scoring target is accessed.
    """

    def __init__(self, student_id: int, *, answer_threshold: float | None = None):
        if type(student_id) is not int or student_id < 0:
            raise ValueError("student_id must be a nonnegative integer")
        if answer_threshold is not None and (
                not isfinite(answer_threshold) or answer_threshold < 0):
            raise ValueError("answer threshold must be finite and nonnegative")
        self.student_id = student_id
        self.answer_threshold = answer_threshold
        self._last_physical: LearningEvent | None = None
        self._last_logical: LearningEvent | None = None
        self._seen_logical: dict[tuple, str] = {}
        self._kc_counts: dict[int, tuple[int, int]] = {}

    @staticmethod
    def _logical_key(event: LearningEvent) -> tuple:
        return (event.student_id, event.question_id,
                frozenset(event.knowledge_point_ids), event.correct,
                event.timestamp_ms)

    def observe(self, event: LearningEvent, *, alias_of: str | None = None) -> EvidenceAudit:
        if event.student_id != self.student_id:
            raise ValueError("detector instance cannot cross students")
        if alias_of is not None and (not isinstance(alias_of, str) or not alias_of):
            raise ValueError("alias_of must be a nonempty event ID or None")
        if self._last_physical is not None and self._last_physical.event_id == event.event_id:
            raise ValueError("physical event_id was already observed")

        valid_alias = (alias_of is not None and self._last_physical is not None and
                       alias_of == self._last_physical.event_id and
                       same_boundary_alias(self._last_physical, event))
        flags: list[str] = []
        if alias_of is not None and not valid_alias:
            flags.append("alias_misfold")
        scores = []
        if alias_of is None:
            key = self._logical_key(event)
            if key in self._seen_logical:
                flags.append("duplicate")
            if (self._last_logical is not None and
                    event.timestamp_ms < self._last_logical.timestamp_ms):
                flags.append("timestamp_nonmonotonic")
            for observation in KCObservation.from_learning_event(event):
                count, correct_count = self._kc_counts.get(
                    observation.knowledge_point_id, (0, 0))
                probability = (correct_count + 1) / (count + 2)
                observed_probability = probability if observation.correct else 1 - probability
                surprise = -log(observed_probability) if count >= MIN_ANSWER_HISTORY else None
                scores.append(EvidenceSurprise(
                    observation.evidence_id, observation.knowledge_point_id,
                    count, probability, surprise,
                    surprise is not None and self.answer_threshold is not None and
                    surprise > self.answer_threshold))
            # Structural alarms are quarantined. Only a clean logical event
            # becomes part of the next event's statistical history.
            if not flags:
                for observation in KCObservation.from_learning_event(event):
                    count, correct_count = self._kc_counts.get(
                        observation.knowledge_point_id, (0, 0))
                    self._kc_counts[observation.knowledge_point_id] = (
                        count + 1, correct_count + observation.correct)
                self._seen_logical.setdefault(key, event.event_id)
                self._last_logical = event
        self._last_physical = event
        return EvidenceAudit(event.event_id, self.student_id, tuple(flags),
                             bool(valid_alias), tuple(scores))


__all__ = (
    "EvidenceLocation", "locate_evidence", "trace_correction_chain",
    "trace_evidence_chain", "trace_event_version", "EvidenceSurprise", "EvidenceAudit",
    "SurpriseCalibration", "EvidenceDetector", "same_boundary_alias",
    "calibrate_surprise", "surprise_percentile",
)
