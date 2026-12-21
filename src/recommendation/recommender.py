"""Pure, deterministic BKT question ranking for the frozen Module ⑤ pilot.

The same ranker is used with all four state providers.  This module neither
updates learner state nor reads data or chooses a KC diversity constraint.
The full sorted candidate list exposes primary scores for the pre-churn tie
diagnostic in PROTOCOL_RECOMMENDATION.md §9.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Collection, Iterable, Mapping

from src.knowledge.estimator import BKTParameters


TARGET_PROBABILITY = 0.7


@dataclass(frozen=True, slots=True)
class QuestionItem:
    item_id: int
    knowledge_point_ids: tuple[int, ...]
    difficulty: float  # Fold 0-1 training correct rate, with frozen KC fallback.

    def __post_init__(self) -> None:
        if type(self.item_id) is not int or self.item_id < 0:
            raise ValueError("item_id must be a nonnegative integer")
        if (not isinstance(self.knowledge_point_ids, tuple) or
                not self.knowledge_point_ids or
                any(type(kc) is not int or kc < 0 for kc in self.knowledge_point_ids) or
                len(set(self.knowledge_point_ids)) != len(self.knowledge_point_ids)):
            raise ValueError("knowledge_point_ids must contain distinct nonnegative integers")
        if not isfinite(self.difficulty) or not 0 <= self.difficulty <= 1:
            raise ValueError("difficulty must be finite and in [0,1]")


@dataclass(frozen=True, slots=True)
class RankedQuestion:
    item: QuestionItem
    predicted_correct: float
    score: float
    difficulty_distance: float


def rank_with_scores(
    items: Iterable[QuestionItem],
    mastery_by_kc: Mapping[int, float],
    params: BKTParameters,
    answered_ids: Collection[int],
    k: int = 5,
) -> tuple[RankedQuestion, ...]:
    """Return *all* eligible items in frozen sort order, including scores.

    Primary score is ``-abs(mean_k BKT_predict(k)-0.7)``.  Exact primary ties
    use training difficulty proximity, then numeric item ID.  The diagnostic
    ``1e-6`` neighbourhood of the fifth score is not used for ranking.
    """
    if not isinstance(params, BKTParameters):
        raise TypeError("params must be BKTParameters")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    answered = set(answered_ids)
    seen = set()
    kc_predictions: dict[int, float] = {}
    ranked = []
    for item in items:
        if not isinstance(item, QuestionItem):
            raise TypeError("items must be QuestionItem values")
        if item.item_id in seen:
            raise ValueError(f"duplicate item_id in catalog: {item.item_id}")
        seen.add(item.item_id)
        if item.item_id in answered:
            continue
        total = 0.0
        for kc in item.knowledge_point_ids:
            predicted = kc_predictions.get(kc)
            if predicted is None:
                mastery = mastery_by_kc.get(kc, params.initial_mastery)
                if not isfinite(mastery) or not 0 <= mastery <= 1:
                    raise ValueError(f"KC {kc} mastery must be finite and in [0,1]")
                predicted = mastery * (1 - params.slip) + (1 - mastery) * params.guess
                kc_predictions[kc] = predicted
            total += predicted
        probability = total / len(item.knowledge_point_ids)
        score = -abs(probability - TARGET_PROBABILITY)
        ranked.append(RankedQuestion(item, probability, score,
                                     abs(item.difficulty - TARGET_PROBABILITY)))
    if len(ranked) < k:
        raise ValueError(f"fewer than {k} eligible questions")
    ranked.sort(key=lambda row: (-row.score, row.difficulty_distance,
                                 row.item.item_id))
    return tuple(ranked)


__all__ = ("QuestionItem", "RankedQuestion", "rank_with_scores", "TARGET_PROBABILITY")
