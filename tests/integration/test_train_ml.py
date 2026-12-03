"""End-to-end training on synthetic splits: search, threshold, MLflow, registry, reports."""

from __future__ import annotations

import mlflow
import pytest

from eip.config import Settings, get_config
from eip.ml.predict import CHAMPION_FILE, load_bundle, predict_one
from eip.ml.train import train_relief_models
from tests.conftest import processed_frame, small_ml_config


@pytest.fixture
def trained(tmp_path):
    cfg = small_ml_config(tmp_path, get_config())
    cfg.paths.processed_dir.mkdir()
    for split, start, seed in [
        ("train", "2025-09-01", 10),
        ("validation", "2026-03-01", 11),
        ("test", "2026-05-01", 12),
    ]:
        processed_frame(400, start, seed).to_parquet(cfg.paths.processed_dir / f"{split}.parquet")
    settings = Settings(_env_file=None, mlflow_tracking_uri=f"sqlite:///{tmp_path}/mlflow.db")
    report = train_relief_models(
        cfg, settings, model_names=["baseline_prior", "logreg", "lightgbm"], register=True
    )
    yield cfg, report
    mlflow.set_tracking_uri(None)


def test_training_report_and_champion(trained):
    cfg, report = trained
    names = [m["name"] for m in report["models"]]
    assert names == ["baseline_prior", "logreg", "lightgbm"]
    assert report["champion"] in {"logreg", "lightgbm"}  # never the baseline
    by_name = {m["name"]: m for m in report["models"]}
    # The synthetic signal is learnable: real models must beat the prior on test.
    for name in ("logreg", "lightgbm"):
        assert (
            by_name[name]["test_metrics"]["pr_auc"]
            > by_name["baseline_prior"]["test_metrics"]["pr_auc"]
        )
    for model in report["models"]:
        assert model["run_id"]
        assert 0 < model["threshold"] < 1


def test_artifacts_reports_and_registry(trained):
    cfg, report = trained
    models = cfg.paths.artifacts_dir / "models"
    assert (models / CHAMPION_FILE).is_file()
    assert (models / "relief_lightgbm.joblib").is_file()
    for name in (
        "model_comparison.md",
        "model_comparison.json",
        "pr_curves_test.png",
        "calibration_champion.png",
        "shap_top_features.png",
    ):
        assert (cfg.paths.reports_dir / "ml" / name).is_file(), name
    version = mlflow.MlflowClient().get_model_version_by_alias("test-relief", "champion")
    assert str(version.version) == report["registered_version"]


def test_champion_bundle_scores_a_record(trained):
    cfg, report = trained
    bundle = load_bundle(cfg.paths.artifacts_dir / "models" / CHAMPION_FILE)
    assert bundle["model_name"] == report["champion"]
    result = predict_one(bundle, {"narrative": "please refund the fee", "product": "Credit card"})
    assert 0 <= result.probability <= 1
