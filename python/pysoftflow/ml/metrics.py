"""Metrics shared by the ML helpers (NumPy only)."""
from __future__ import annotations

import numpy as np

__all__ = ["roc_auc"]


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve via the rank statistic, with mid-ranks for ties
    (no sklearn dependency). NaN when one class is missing."""
    y_true = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    pos = s[y_true == 1]
    neg = s[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mid-ranks: tied scores share the mean of their ranks, so a constant
    # score gives AUC 0.5 whatever the label order.
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size, dtype=float)
    sorted_s = s[order]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    r_pos = ranks[y_true == 1].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))
