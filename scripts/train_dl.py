"""Train the PyTorch relief-risk model and compare it with the Milestone 4 models.

Usage (from the repository root, virtual environment active):

    python scripts\\train_dl.py                        # text encoder from config (learned)
    python scripts\\train_dl.py --encoder minilm       # add frozen MiniLM sentence embeddings
    python scripts\\train_dl.py --resume               # continue a stopped run

Writes artifacts/models/relief_pytorch_<encoder>.joblib, checkpoints in
artifacts/dl/<encoder>/, reports/dl/*, and an MLflow run.
"""

from __future__ import annotations

import argparse
import logging
import sys

from eip.config import get_config, get_settings
from eip.exceptions import EIPError
from eip.logging_setup import setup_logging

logger = logging.getLogger("train_dl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoder", choices=["learned", "minilm"])
    parser.add_argument("--resume", action="store_true", help="continue from the last epoch")
    args = parser.parse_args()

    setup_logging("train_dl")
    from eip.dl.train import train_dl  # heavy imports after logging is ready

    cfg = get_config()
    if args.encoder:
        cfg = cfg.model_copy(
            update={"dl": cfg.dl.model_copy(update={"text_encoder": args.encoder})}
        )
    try:
        report = train_dl(cfg, get_settings(), resume=args.resume)
    except EIPError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("%-22s %10s %11s %10s", "model", "val PR-AUC", "test PR-AUC", "test top20")
    t, v = report["test_metrics"], report["val_metrics"]
    logger.info(
        "%-22s %10.4f %11.4f %9.1f%%",
        report["model"],
        v["pr_auc"],
        t["pr_auc"],
        100 * t["top20_capture"],
    )
    for m in report["ml_reference"]:
        logger.info(
            "%-22s %10.4f %11.4f %9.1f%%",
            m["name"],
            m["val_pr_auc"],
            m["test_pr_auc"],
            100 * m["test_top20_capture"],
        )
    logger.info(
        "Best epoch %d of %d; report: reports/dl/dl_report_%s.md",
        report["best_epoch"],
        report["epochs_run"],
        cfg.dl.text_encoder,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
