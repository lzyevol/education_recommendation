"""二分类预测指标；AUC 按全部事前预测的秩精确计算。"""

from array import array
from math import isfinite

import numpy as np


class BinaryMetrics:
    def __init__(self):
        self.probabilities = array("d")
        self.labels = bytearray()

    def add(self, probability: float, label: int) -> None:
        if not isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("预测概率必须在 [0, 1] 内")
        if label not in (0, 1):
            raise ValueError("标签必须为 0 或 1")
        self.probabilities.append(probability)
        self.labels.append(label)

    def summarize(self) -> dict:
        n = len(self.labels)
        if not n:
            return {"count": 0, "positive": 0, "negative": 0,
                    "auc": None, "acc": None, "brier": None,
                    "majority_correct_acc": None}
        scores = np.frombuffer(self.probabilities, dtype=np.float64)
        labels = np.frombuffer(self.labels, dtype=np.uint8)
        positives = int(labels.sum())
        negatives = n - positives
        brier = float(np.mean((scores - labels) ** 2))
        acc = float(np.mean((scores >= 0.5) == labels))

        auc = None
        if positives and negatives:
            order = np.argsort(scores, kind="stable")
            sorted_scores = scores[order]
            sorted_labels = labels[order]
            starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_scores)) + 1))
            counts = np.diff(np.concatenate((starts, [n])))
            positive_counts = np.add.reduceat(sorted_labels, starts).astype(np.float64)
            negative_counts = counts - positive_counts
            negatives_before = np.cumsum(negative_counts) - negative_counts
            favorable = np.sum(
                positive_counts * (negatives_before + negative_counts / 2)
            )
            auc = float(favorable / (positives * negatives))

        return {
            "count": n,
            "positive": positives,
            "negative": negatives,
            "auc": auc,  # 单一类别时无法计算，使用 JSON null
            "acc": acc,
            "brier": brier,
            "majority_correct_acc": positives / n,
        }
