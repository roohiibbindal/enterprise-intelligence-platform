"""Monitor the relief-risk model: drift, performance, company changes and live API traffic.

Usage:  python scripts\\monitor.py
Writes reports\\monitoring\\monitoring_report.md (+ .json and two charts) and logs the run
to MLflow (experiment "monitoring"). Needs the trained model (train_ml.py) and the splits.
"""

from __future__ import annotations

import argparse
import logging
import sys

import mlflow

from eip.config import get_config, get_settings
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging
from eip.monitoring.live import summarize_log
from eip.monitoring.prediction_log import PredictionLog
from eip.monitoring.report import run_monitoring, write_monitoring_report
from eip.tracking.mlflow_utils import setup_mlflow

logger = logging.getLogger("monitor")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    setup_logging("monitor")
    cfg, settings = get_config(), get_settings()
    try:
        report = run_monitoring(cfg)
    except EIPError as exc:
        logger.error("%s", exc)
        return 1
    log = PredictionLog(cfg.paths.logs_dir / cfg.api.prediction_log)
    report["live"] = summarize_log(log.read(), report["reference_score_bins"], cfg.monitoring)
    path = write_monitoring_report(report, cfg.paths.reports_dir / "monitoring")

    decision = report["windows"][-1]
    logger.info("Decision period %s: status %s", decision["name"], decision["status"])
    for alert in decision["alerts"]:
        logger.info("  %s (%s): %s", alert["level"], alert["check"], alert["detail"])
    logger.info("Recommendation: %s", report["recommendation"])
    logger.info("Live log: %d records %s", report["live"]["records"], report["live"]["by_kind"])

    if not args.no_mlflow:
        setup_mlflow(cfg, settings, cfg.monitoring.experiment_name)
        with mlflow.start_run(run_name=f"monitor-{decision['name']}"):
            mlflow.log_params(
                {
                    "model": report["model"],
                    "decision_window": decision["name"],
                    "status": decision["status"],
                }
            )
            # One step per period, so the MLflow UI draws each metric as a trend line.
            for step, w in enumerate(report["windows"][:-1]):
                metrics = {
                    "score_psi": w["score_psi"],
                    "max_input_psi": max(w["feature_psi"].values()),
                    "completeness": w["completeness"],
                }
                if w["metrics"]:
                    metrics |= {
                        "pr_auc": w["metrics"]["pr_auc"],
                        "calibration_gap": w["calibration_gap"],
                    }
                mlflow.log_metrics(metrics, step=step)
            if decision["metrics"]:
                mlflow.log_metrics(
                    {
                        "decision_pr_auc": decision["metrics"]["pr_auc"],
                        "decision_score_psi": decision["score_psi"],
                        "decision_alerts": len(decision["alerts"]),
                    }
                )
            mlflow.log_artifacts(str(path.parent), artifact_path="report")
    logger.info("Report: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
