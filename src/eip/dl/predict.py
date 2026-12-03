"""Score complaints with a saved PyTorch bundle (same record format as ``eip.ml.predict``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from eip.config import AppConfig, get_config
from eip.dl.model import ReliefNet
from eip.dl.train import predict_scores
from eip.exceptions import ModelNotFoundError
from eip.ml.predict import models_dir, prepare_records


def load_dl_bundle(encoder: str = "learned", path: Path | None = None) -> dict[str, Any]:
    """Load a PyTorch bundle and rebuild its network with the trained weights."""
    path = path or models_dir() / f"relief_pytorch_{encoder}.joblib"
    if not path.is_file():
        raise ModelNotFoundError(f"No model at {path}. Run: python scripts\\train_dl.py")
    bundle = joblib.load(path)
    model = ReliefNet(**bundle["model_config"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    bundle["model"] = model
    return bundle


def predict_dl_frame(
    bundle: dict[str, Any], frame: pd.DataFrame, cfg: AppConfig | None = None
) -> pd.DataFrame:
    """Probability and flag for each row of a frame prepared by ``prepare_records``."""
    sentence = None
    if bundle["text_encoder"] == "minilm":
        from eip.embeddings.encoder import load_encoder

        cfg = cfg or get_config()
        sentence = (
            load_encoder(cfg)
            .encode(frame["narrative"].tolist(), normalize_embeddings=True, show_progress_bar=False)
            .astype(np.float32)
        )
    inputs = bundle["preprocessor"].transform(frame, sentence)
    probability = predict_scores(bundle["model"], inputs)
    return pd.DataFrame(
        {"probability": probability, "flagged": probability >= bundle["threshold"]},
        index=frame.index,
    )


def predict_dl_records(bundle: dict[str, Any], records: list[dict[str, Any]]) -> pd.DataFrame:
    return predict_dl_frame(bundle, prepare_records(records))
