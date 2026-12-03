"""Train, tune and evaluate the relief-risk models; register the champion in MLflow.

Usage (from the repository root, virtual environment active):

    python scripts\\train_ml.py                              # all models
    python scripts\\train_ml.py --models logreg lightgbm     # a subset
    python scripts\\train_ml.py --no-register                # skip the MLflow registry

Writes artifacts/models/*.joblib, reports/ml/*, and MLflow runs (view them with
`mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db`).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from eip.config import get_config, get_settings
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging
from eip.ml.models import MODEL_SPECS

logger = logging.getLogger("train_ml")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=[s.name for s in MODEL_SPECS])
    parser.add_argument("--no-register", action="store_true", help="do not touch the registry")
    args = parser.parse_args()

    setup_logging("train_ml")
    from eip.ml.train import train_relief_models  # heavy imports after logging is ready

    start = time.perf_counter()
    try:
        report = train_relief_models(
            get_config(), get_settings(), model_names=args.models, register=not args.no_register
        )
    except EIPError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("%-20s %10s %10s %10s", "model", "val PR-AUC", "test PR-AUC", "test top20")
    for r in report["models"]:
        logger.info(
            "%-20s %10.4f %10.4f %9.1f%%",
            r["name"],
            r["val_metrics"]["pr_auc"],
            r["test_metrics"]["pr_auc"],
            100 * r["test_metrics"]["top20_capture"],
        )
    logger.info(
        "Champion: %s (registered version %s)", report["champion"], report["registered_version"]
    )
    logger.info(
        "Report: reports/ml/model_comparison.md | total %.0f s", time.perf_counter() - start
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
