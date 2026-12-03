"""Drift statistics, alert rules, completeness handling and the live-log summary."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eip.config import MonitoringConfig
from eip.monitoring.drift import (
    categorical_psi,
    evaluate_window,
    mark_provisional,
    numeric_psi,
    psi,
    psi_against_bins,
    recommendation,
    score_bins,
)
from eip.monitoring.live import summarize_log
from eip.monitoring.prediction_log import PredictionLog, text_fingerprint

CFG = MonitoringConfig()
rng = np.random.default_rng(0)


def test_psi_known_values():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0
    # (0.7-0.5)ln(0.7/0.5) + (0.3-0.5)ln(0.3/0.5)
    assert psi([0.5, 0.5], [0.7, 0.3]) == pytest.approx(0.0673 + 0.1022, abs=1e-3)
    assert psi([1.0, 0.0], [0.0, 1.0]) > 5  # empty bins do not break the log


def test_numeric_psi_stable_vs_shifted():
    ref = pd.Series(rng.normal(0, 1, 20000))
    assert numeric_psi(ref, pd.Series(rng.normal(0, 1, 5000)), 10) < 0.02
    assert numeric_psi(ref, pd.Series(rng.normal(1, 1, 5000)), 10) > 0.25


def test_categorical_psi_groups_rare_and_new_categories():
    ref = pd.Series(["a"] * 50 + ["b"] * 30 + ["c"] * 20)
    assert categorical_psi(ref, ref.copy(), top=5) == pytest.approx(0, abs=1e-9)
    # with top=2, "c" and an unseen "z" both fall into "other": same share -> no drift
    cur = pd.Series(["a"] * 50 + ["b"] * 30 + ["z"] * 20)
    assert categorical_psi(ref, cur, top=2) == pytest.approx(0, abs=1e-9)
    assert categorical_psi(ref, pd.Series(["a"] * 100), top=5) > 0.25


def test_score_bins_round_trip():
    ref = rng.beta(2, 8, 10000)
    bins = score_bins(ref, 10)
    assert len(bins["shares"]) == 10 and sum(bins["shares"]) == pytest.approx(1)
    assert psi_against_bins(bins, rng.beta(2, 8, 3000)) < 0.03
    assert psi_against_bins(bins, rng.beta(5, 5, 3000)) > 0.25


def frame(n, relief_rate, company="Bank A", days=30):
    dates = pd.date_range("2026-07-01", periods=days).repeat(n // days + 1)[:n]
    return pd.DataFrame(
        {
            "date_received": dates,
            "product": "Credit card",
            "sub_product": "x",
            "issue": "y",
            "sub_issue": "z",
            "company": company,
            "state": "CA",
            "tag_older_american": False,
            "tag_servicemember": False,
            "word_count": rng.integers(50, 300, n),
            "redaction_count": rng.integers(0, 5, n),
            "target_relief": pd.array((rng.random(n) < relief_rate).astype(int), dtype="Int64"),
        }
    )


def test_window_alerts_for_performance_and_company_drift():
    train = frame(3000, 0.2)
    window = frame(600, 0.2)
    window.loc[:299, "company"] = "Changed Co"
    window.loc[:299, "target_relief"] = 1  # this company now always gives relief
    scores = np.full(600, 0.1)  # the model still predicts 10% for everyone: no ranking
    result = evaluate_window(
        "Jul", window, scores, train, rng.random(5000), 0.2, baseline_pr_auc=0.9, cfg=CFG
    )
    checks = {a["check"] for a in result.alerts}
    assert {"performance", "calibration", "company concept drift", "score drift"} <= checks
    assert result.status == "alert"
    assert result.company_gaps[0]["company"] == "Changed Co"
    assert recommendation([result]).startswith("Retrain")


def test_incomplete_window_becomes_provisional():
    train = frame(3000, 0.2)
    window = frame(200, 0.2)
    window["company"] = "Brand new"
    result = evaluate_window(
        "late", window, rng.random(200), train, rng.random(5000), 0.5, None, CFG
    )
    assert result.status == "alert"  # company PSI is huge
    mark_provisional(result, completeness=0.25, minimum=CFG.min_completeness)
    assert result.provisional and result.status == "provisional"
    assert all(a["level"] == "info" for a in result.alerts)
    assert "25%" in result.alerts[0]["detail"]


def test_stable_window_needs_no_action():
    train = frame(3000, 0.2)
    window = frame(1000, 0.2)
    y = window["target_relief"].astype(int).to_numpy()
    scores = np.clip(0.2 + 0.5 * (y - 0.2) + rng.normal(0, 0.05, len(y)), 0, 1)
    ref = np.clip(
        0.2
        + 0.5 * (frame(3000, 0.2)["target_relief"].astype(int).to_numpy() - 0.2)
        + rng.normal(0, 0.05, 3000),
        0,
        1,
    )
    result = evaluate_window("ok", window, scores, train, ref, 0.3, baseline_pr_auc=0.9, cfg=CFG)
    assert result.status == "ok", result.alerts
    assert recommendation([result]).startswith("No action")


def test_live_summary(tmp_path):
    log = PredictionLog(tmp_path / "p.jsonl")
    for p in rng.beta(2, 8, 600):
        log.write(
            "risk",
            {
                "probability": float(p),
                "flagged": p > 0.3,
                "model": "m",
                "product": "Credit card",
                "narrative_sha": text_fingerprint("x"),
            },
        )
    log.write("ask", {"refused": True, "unsupported": False, "llm_seconds": 10})
    log.write("ask", {"refused": False, "unsupported": True, "llm_seconds": 20})
    bins = score_bins(rng.beta(2, 8, 5000), 10)
    s = summarize_log(log.read(), bins, CFG)
    assert s["records"] == 602 and s["by_kind"] == {"ask": 2, "risk": 600}
    assert s["risk"]["score_psi"] < 0.1
    assert s["ask"] == {"n": 2, "refused": 0.5, "unsupported": 0.5, "median_llm_seconds": 15.0}
    assert any(a["check"] == "answers without citations" for a in s["alerts"])
    assert summarize_log([], bins, CFG)["records"] == 0
    few = summarize_log(log.read()[:120], bins, CFG)
    assert few["risk"]["score_psi"] is None  # too few scores for a reliable PSI


def test_config_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        MonitoringConfig(psi_warn=0.3, psi_alert=0.2)
