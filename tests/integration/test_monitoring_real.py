"""Monitoring on the real splits with the trained champion (skipped if either is missing)."""

from __future__ import annotations

import pytest

from eip.config import get_config
from eip.ml.predict import CHAMPION_FILE, models_dir


def splits_ready() -> bool:
    processed = get_config().paths.processed_dir
    return all(
        (processed / f"{s}.parquet").is_file()
        for s in ("train", "validation", "test", "prod_stream")
    )


@pytest.mark.skipif(
    not (models_dir() / CHAMPION_FILE).is_file() or not splits_ready(),
    reason="model or splits not built",
)
def test_monitoring_on_real_data(tmp_path):
    from eip.monitoring.report import run_monitoring, write_monitoring_report

    report = run_monitoring(get_config())
    decision = report["windows"][-1]
    assert report["decision_window"] == decision["name"] and decision["kind"] == "decision"
    assert all(w["completeness"] > 0 for w in report["windows"])
    # the newest complete data ranks about as well as the test period did
    assert abs(decision["metrics"]["pr_auc"] - report["baseline_pr_auc"]) < 0.1
    assert report["recommendation"]
    path = write_monitoring_report(report, tmp_path)
    assert (tmp_path / "drift_by_period.png").is_file() and "Recommendation" in path.read_text(
        encoding="utf-8"
    )
