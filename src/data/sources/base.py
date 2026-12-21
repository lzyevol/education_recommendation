"""Small source boundary: raw columns stop here; consumers see LearningEvent."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from src.data.learning_event import LearningEvent


DEVELOPMENT_FOLDS = frozenset({0, 1, 2, 3})


def validate_filters(student_ids=None, folds=None, max_rows=None):
    """Keep this delivery restricted to development data, preserving row order."""
    if student_ids is not None:
        student_ids = set(student_ids)
        if any(type(uid) is not int or uid < 0 for uid in student_ids):
            raise ValueError("student_ids must contain nonnegative integers")
    folds = set(DEVELOPMENT_FOLDS if folds is None else folds)
    if any(type(fold) is not int for fold in folds) or not folds <= DEVELOPMENT_FOLDS:
        raise ValueError("demo sources allow only development folds 0--3")
    if max_rows is not None and (type(max_rows) is not int or max_rows < 0):
        raise ValueError("max_rows must be a nonnegative integer or None")
    return student_ids, folds, max_rows


class Source(ABC):
    def kc_names(self) -> dict[int, str]:
        """Optional display metadata. A missing entry is shown as its ID."""
        return {}

    @abstractmethod
    def describe(self) -> dict[str, str]:
        """Map normalized field names to original table columns."""

    @abstractmethod
    def iter_events(self, **filters) -> Iterator[LearningEvent]:
        """Yield physical records in source order with stable provenance."""
