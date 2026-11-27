"""Tests for validation confidence operating-point selection."""

import numpy as np

from scripts.tune_inference_thresholds import choose_threshold, threshold_table


def test_threshold_selection_prefers_coverage_at_target_precision() -> None:
    y_true = np.array([0, 1, 1, 0], dtype=np.int32)
    probabilities = np.array(
        [[0.95, 0.05], [0.20, 0.80], [0.40, 0.60], [0.55, 0.45]],
        dtype=np.float32,
    )
    rows = threshold_table(y_true, probabilities, np.array([0.50, 0.70, 0.90]))
    selected = choose_threshold(rows, target_precision=1.0)
    assert selected["threshold"] == 0.50
    assert selected["coverage"] == 1.0
    assert selected["precision"] == 1.0


def test_threshold_selection_has_fallback_when_target_is_unreachable() -> None:
    y_true = np.array([0, 0, 1], dtype=np.int32)
    probabilities = np.array(
        [[0.60, 0.40], [0.20, 0.80], [0.55, 0.45]],
        dtype=np.float32,
    )
    rows = threshold_table(y_true, probabilities, np.array([0.50, 0.70]))
    selected = choose_threshold(rows, target_precision=0.99)
    assert selected in rows
    assert selected["accepted"] > 0
