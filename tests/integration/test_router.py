"""End-to-end router training on synthetic data: champion, bundle, routing, report."""

from __future__ import annotations

import mlflow
import pandas as pd

from eip.config import Settings, get_config
from eip.nlp.classify import load_router, route, train_router
from tests.conftest import processed_frame, small_ml_config

WORDS = {
    "Credit card": "card statement interest purchase dispute",
    "Debt collection": "collector debt calls validation letter",
    "Mortgage": "escrow mortgage servicer payment foreclosure",
}


def frame(n: int, start: str, seed: int) -> pd.DataFrame:
    f = processed_frame(n, start, seed)
    f["narrative"] = [f"{WORDS[p]} complaint {seed}-{i}" for i, p in enumerate(f["product"])]
    return f


def test_router_end_to_end(tmp_path):
    base = small_ml_config(tmp_path, get_config())
    cfg = base.model_copy(
        update={
            "nlp": base.nlp.model_copy(
                update={"router_c_grid": [0.3, 1.0], "router_class_weights": [None]}
            )
        }
    )
    cfg.paths.processed_dir.mkdir()
    for split, start, seed in [
        ("train", "2025-09-01", 50),
        ("validation", "2026-03-01", 51),
        ("test", "2026-05-01", 52),
    ]:
        frame(300, start, seed).to_parquet(cfg.paths.processed_dir / f"{split}.parquet")
    settings = Settings(_env_file=None, mlflow_tracking_uri=f"sqlite:///{tmp_path}/mlflow.db")
    try:
        report = train_router(cfg, settings)
    finally:
        mlflow.set_tracking_uri(None)

    assert {m["name"] for m in report["models"]} == {"tfidf_linearsvc", "tfidf_logreg"}
    champ = next(m for m in report["models"] if m["name"] == report["champion"])
    assert champ["test"]["macro_f1"] > 0.9  # the synthetic vocabularies are separable
    assert (cfg.paths.reports_dir / "nlp" / "router_report.md").is_file()
    assert (cfg.paths.reports_dir / "nlp" / "router_confusion_test.png").is_file()

    router = load_router(cfg.paths.artifacts_dir / "models" / "product_router.joblib")
    top = route(router, "The debt collector keeps calls about a debt", top_k=2)
    assert top[0]["product"] == "Debt collection"
    assert len(top) == 2 and top[0]["score"] >= top[1]["score"]
