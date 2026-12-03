"""Tests for eip.ml.evaluate: threshold choice and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from eip.ml.evaluate import choose_threshold, compute_metrics, top_share_capture


def test_threshold_is_highest_meeting_target_recall():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.5, 0.4, 0.3, 0.1, 0.05])
    t = choose_threshold(y, s, target_recall=0.75)
    assert t == pytest.approx(0.7)  # catches 3 of 4 positives with the fewest flags
    assert ((s >= t) & (y == 1)).sum() / y.sum() >= 0.75


def test_threshold_for_full_recall():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.3, 0.1])
    assert choose_threshold(y, s, target_recall=0.99) == pytest.approx(0.3)


def test_top_share_capture():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    perfect = np.linspace(1, 0, 10)
    assert top_share_capture(y, perfect, 0.2) == 1.0
    assert top_share_capture(y, perfect[::-1], 0.2) == 0.0


def test_compute_metrics_values():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.2, 0.6, 0.4])
    m = compute_metrics(y, s, threshold=0.5)
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["flagged_share"] == 0.5 and m["base_rate"] == 0.5
    assert 0 <= m["brier"] <= 1


def test_calibration_gap_flags_changed_group():
    import pandas as pd

    from eip.ml.evaluate import calibration_gap_by_group

    groups = pd.Series(["stable"] * 200 + ["changed"] * 200)
    y = np.array([0] * 180 + [1] * 20 + [1] * 190 + [0] * 10)
    scores = np.array([0.1] * 200 + [0.05] * 200)
    table = calibration_gap_by_group(groups, y, scores, min_rows=100)
    assert table.index[0] == "changed"
    assert table.loc["changed", "gap"] == pytest.approx(0.9)
