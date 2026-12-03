"""End-to-end PyTorch training on synthetic splits: report, bundle, MLflow, prediction."""

from __future__ import annotations

import mlflow

from eip.config import Settings, get_config
from eip.dl.predict import load_dl_bundle, predict_dl_records
from eip.dl.train import train_dl
from tests.conftest import processed_frame, small_ml_config


def test_train_dl_end_to_end(tmp_path):
    base = small_ml_config(tmp_path, get_config())
    dl = base.dl.model_copy(update={"max_epochs": 3, "batch_size": 64, "vocab_max_features": 500})
    cfg = base.model_copy(update={"dl": dl})
    cfg.paths.processed_dir.mkdir()
    for split, start, seed in [
        ("train", "2025-09-01", 40),
        ("validation", "2026-03-01", 41),
        ("test", "2026-05-01", 42),
    ]:
        processed_frame(500, start, seed).to_parquet(cfg.paths.processed_dir / f"{split}.parquet")
    settings = Settings(_env_file=None, mlflow_tracking_uri=f"sqlite:///{tmp_path}/mlflow.db")

    try:
        report = train_dl(cfg, settings)
    finally:
        mlflow.set_tracking_uri(None)

    assert report["model"] == "pytorch_learned"
    assert 1 <= report["best_epoch"] <= report["epochs_run"] <= 3
    assert report["test_metrics"]["pr_auc"] > report["test_metrics"]["base_rate"]
    assert (cfg.paths.reports_dir / "dl" / "dl_report_learned.md").is_file()
    assert (cfg.paths.reports_dir / "dl" / "training_curves_learned.png").is_file()

    bundle = load_dl_bundle(
        path=cfg.paths.artifacts_dir / "models" / "relief_pytorch_learned.joblib"
    )
    out = predict_dl_records(
        bundle,
        [
            {"narrative": "please refund the {$40.00} charge", "product": "Credit card"},
            {"narrative": "the letter explained the policy", "product": "Credit card"},
        ],
    )
    assert out["probability"].between(0, 1).all()
    assert out["probability"].iloc[0] > out["probability"].iloc[1]
