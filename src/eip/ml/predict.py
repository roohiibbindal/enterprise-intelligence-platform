"""Reusable prediction pipeline: load a saved model bundle and score complaints.

A bundle is a dict saved with joblib by ``eip.ml.train``. It holds the fitted
scikit-learn pipeline (features + model), the decision threshold chosen on validation,
and metadata. The API (Milestone 9) and Streamlit (Milestone 10) use this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from eip.config import AppConfig, get_config
from eip.data.clean import clean_narrative, count_redactions
from eip.exceptions import DataValidationError, ModelNotFoundError
from eip.features.build import CATEGORICAL_COLUMNS, COMPANY_COLUMN

CHAMPION_FILE = "relief_champion.joblib"
REQUIRED_FIELDS = ("narrative", "product")


@dataclass(frozen=True)
class RiskPrediction:
    probability: float
    flagged: bool
    threshold: float
    model_name: str


def models_dir(cfg: AppConfig | None = None) -> Path:
    return (cfg or get_config()).paths.artifacts_dir / "models"


def load_bundle(path: Path | None = None) -> dict[str, Any]:
    """Load a model bundle (default: the champion). Raises if it has not been trained."""
    path = path or models_dir() / CHAMPION_FILE
    if not path.is_file():
        raise ModelNotFoundError(f"No model at {path}. Run: python scripts\\train_ml.py")
    return joblib.load(path)


def prepare_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Turn raw complaint dicts into the columns the feature pipeline expects.

    Only ``narrative`` and ``product`` are required. Derived fields (word count,
    redaction count) are computed here exactly as in the data pipeline, and missing
    optional categories become "missing", so an API caller cannot get them wrong.
    """
    if not records:
        raise DataValidationError("No records to score")
    rows = []
    for i, record in enumerate(records):
        missing = [f for f in REQUIRED_FIELDS if not str(record.get(f) or "").strip()]
        if missing:
            raise DataValidationError(f"Record {i} is missing required fields: {missing}")
        narrative = clean_narrative(str(record["narrative"]))
        row = {col: record.get(col) or pd.NA for col in [*CATEGORICAL_COLUMNS, COMPANY_COLUMN]}
        row.update(
            narrative=narrative,
            word_count=len(narrative.split()),
            redaction_count=count_redactions(narrative),
            tag_older_american=bool(record.get("tag_older_american", False)),
            tag_servicemember=bool(record.get("tag_servicemember", False)),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def predict_frame(bundle: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Relief probability and flag for every row of an already-prepared frame."""
    probability = bundle["pipeline"].predict_proba(frame)[:, 1]
    return pd.DataFrame(
        {"probability": probability, "flagged": probability >= bundle["threshold"]},
        index=frame.index,
    )


def predict_one(bundle: dict[str, Any], record: dict[str, Any]) -> RiskPrediction:
    """Score a single complaint dict."""
    result = predict_frame(bundle, prepare_records([record])).iloc[0]
    return RiskPrediction(
        probability=round(float(result["probability"]), 4),
        flagged=bool(result["flagged"]),
        threshold=round(float(bundle["threshold"]), 4),
        model_name=bundle["model_name"],
    )
