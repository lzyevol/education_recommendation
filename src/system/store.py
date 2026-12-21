"""Persistence boundary for a source-bound, append-only student journal."""

from dataclasses import dataclass
from typing import Protocol

from src.data.knowledge_state import KnowledgeState
from src.data.learning_event import LearningEvent
from src.memory.updater import EvidenceCorrection


@dataclass(frozen=True)
class Dataset:
    source: str
    seed: int | None
    faults: tuple[str, ...]
    model_hash: str


@dataclass(frozen=True)
class Edit:
    event_id: str
    correction: EvidenceCorrection


@dataclass(frozen=True)
class Delta:
    state: KnowledgeState
    weight: int


@dataclass(frozen=True)
class Journal:
    events: tuple[LearningEvent, ...]
    edits: tuple[Edit, ...]
    # One group per version, in order. Only changed or touched KCs are stored.
    deltas: tuple[tuple[Delta, ...], ...]
    current: dict[int, KnowledgeState]

    @property
    def version(self):
        return len(self.deltas)

    def state_at(self, version: int) -> dict[int, KnowledgeState]:
        if type(version) is not int or not 0 <= version <= self.version:
            raise ValueError("版本超出该学生的记录范围")
        return {d.state.knowledge_point_id: d.state
                for group in self.deltas[:version] for d in group}


class Store(Protocol):
    """Each batch insert or version append is atomic for one student."""

    def dataset(self) -> Dataset | None: ...
    def digest(self, uid: int) -> str | None: ...
    def insert(self, dataset: Dataset, uid: int, digest: str, log: Journal) -> None: ...
    def load(self, uid: int) -> Journal: ...
    def locate(self, evidence_id: str) -> tuple[int, str]: ...
    def append(self, uid: int, expected_version: int, edit: Edit,
               changes: tuple[Delta, ...]) -> None: ...
    def counts(self) -> dict[str, int]: ...
