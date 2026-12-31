"""Metrics shared by the vision and QA pipelines. Pure NumPy, so they are easy to test."""

from __future__ import annotations

from collections.abc import Callable
from math import comb

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def summarize_confusion(cm: np.ndarray, names: list[str]) -> dict:
    """Accuracy, balanced accuracy, macro-F1 and per-class recall/precision."""
    cm = np.asarray(cm)
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    present = support > 0
    return {
        "n": int(cm.sum()),
        "accuracy": float(tp.sum() / cm.sum()),
        "majority_baseline": float(support.max() / cm.sum()),
        "balanced_accuracy": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "per_class": {
            n: {"recall": float(r), "precision": float(p), "support": int(s)}
            for n, r, p, s in zip(names, recall, precision, support, strict=True)
        },
    }


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in np.unique(y_true)]))


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            gap = abs((pred[mask] == y_true[mask]).mean() - conf[mask].mean())
            ece += mask.mean() * gap
    return float(ece)


def bootstrap_ci(
    metric: Callable[..., float], *arrays: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile bootstrap interval, resampling examples."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        stats.append(metric(*(a[i] for a in arrays)))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Two-sided exact McNemar p-value for two systems scored on the same items."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def threshold_for_sensitivity(scores: np.ndarray, positive: np.ndarray, target: float) -> float:
    """Highest threshold whose sensitivity on this data is at least `target`."""
    pos = np.sort(scores[positive])[::-1]
    if len(pos) == 0:
        raise ValueError("No positive examples: cannot choose a threshold")
    k = int(np.ceil(target * len(pos)))
    return float(pos[max(k, 1) - 1])


def threshold_for_accuracy(probs: np.ndarray, y_true: np.ndarray, target: float) -> float:
    """Lowest confidence cut-off at which the kept predictions reach `target` accuracy.

    Returns 1.0 (keep almost nothing) if no cut-off reaches it.
    """
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    order = np.argsort(-conf)
    running = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(running >= target)
    return float(conf[order][ok[-1]]) if len(ok) else 1.0
