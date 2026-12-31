import numpy as np
import pytest

from medai.metrics import (
    bootstrap_ci,
    confusion,
    expected_calibration_error,
    mcnemar_exact,
    softmax,
    summarize_confusion,
    threshold_for_accuracy,
    threshold_for_sensitivity,
)


def test_confusion_and_summary():
    y, p = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1])
    s = summarize_confusion(confusion(y, p, 2), ["a", "b"])
    assert s["accuracy"] == 0.75
    assert s["balanced_accuracy"] == pytest.approx((2 / 3 + 1) / 2)
    assert s["majority_baseline"] == 0.75
    assert s["per_class"]["b"]["precision"] == 0.5


def test_softmax_is_stable_for_large_logits():
    assert softmax(np.array([[1e4, 0.0]])).tolist() == [[1.0, 0.0]]


def test_ece_zero_when_calibrated_and_large_when_overconfident():
    y = np.array([0, 0, 0, 1])
    assert expected_calibration_error(np.tile([0.75, 0.25], (4, 1)), y) == pytest.approx(0)
    assert expected_calibration_error(np.tile([1.0, 0.0], (4, 1)), y) == pytest.approx(0.25)


def test_mcnemar():
    a = np.array([True] * 10)
    assert mcnemar_exact(a, a) == 1.0
    assert mcnemar_exact(a, ~a) == pytest.approx(2 / 2**10)


def test_sensitivity_threshold_meets_target():
    scores = np.array([0.9, 0.8, 0.3, 0.1, 0.7])
    pos = np.array([True, True, True, True, False])
    t = threshold_for_sensitivity(scores, pos, 0.75)
    assert t == 0.3 and (scores[pos] >= t).mean() >= 0.75


def test_accuracy_threshold():
    probs = np.array([[0.99, 0.01], [0.9, 0.1], [0.6, 0.4]])
    assert threshold_for_accuracy(probs, np.array([0, 0, 1]), 0.95) == 0.9
    assert threshold_for_accuracy(probs, np.array([1, 1, 1]), 0.95) == 1.0


def test_bootstrap_contains_estimate():
    x = np.array([0, 1] * 50)
    lo, hi = bootstrap_ci(lambda a: float(a.mean()), x)
    assert lo < 0.5 < hi
