"""Per-prediction explanations (SHAP values) with readable feature names.

* LightGBM: the library's built-in TreeSHAP (``pred_contrib=True``), exact SHAP values.
* Random forest: ``shap.TreeExplainer`` (exact TreeSHAP).
* Logistic regression: for a linear model with independent features the SHAP value of
  feature j is ``coef_j * (x_j - mean_j)``, using the training-set feature means stored
  in the model bundle.

Values are on the model's raw output scale (log-odds for LightGBM and logistic
regression, probability for the random forest), so only their signs and relative sizes
should be read, not their absolute values.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from eip.features.build import readable_feature_name  # noqa: E402

INK, INK_2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def shap_values(bundle: dict, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """SHAP values for each row of ``frame``: (values, feature_matrix, feature_names)."""
    features = bundle["pipeline"].named_steps["features"]
    model = bundle["pipeline"].named_steps["model"]
    X = features.transform(frame)  # noqa: N806 - conventional name for a feature matrix
    names = list(features.get_feature_names_out())

    if isinstance(model, DummyClassifier):
        return np.zeros(X.shape), _dense(X), names
    if isinstance(model, LogisticRegression):
        values = (_dense(X) - bundle["feature_means"]) * model.coef_[0]
        return values, _dense(X), names

    if isinstance(model, LGBMClassifier):
        # LightGBM's built-in TreeSHAP: exact SHAP values; the last column is the bias.
        contrib = model.booster_.predict(X, pred_contrib=True)
        return _dense(contrib)[:, :-1], _dense(X), names

    values = shap.TreeExplainer(model).shap_values(_dense(X))
    if isinstance(values, list):  # older SHAP API: one array per class
        values = values[1]
    values = _dense(values)
    if values.ndim == 3:  # (rows, features, classes): keep the "relief" class
        values = values[:, :, 1]
    return values, _dense(X), names


def top_contributions(bundle: dict, record: pd.DataFrame, top_k: int = 8) -> list[dict]:
    """The ``top_k`` features that moved this one prediction most, strongest first."""
    values, X, names = shap_values(bundle, record.iloc[:1])  # noqa: N806
    order = np.argsort(-np.abs(values[0]))[:top_k]
    out = []
    for j in order:
        name = readable_feature_name(names[j])
        present = X[0, j] != 0
        if name.startswith("word:"):
            name += " (present)" if present else " (absent)"
        elif " = " in name and not present:
            # A one-hot category this complaint does NOT have, e.g. "issue ≠ Communication".
            name = name.replace(" = ", " ≠ ", 1)
        out.append(
            {
                "feature": name,
                "contribution": round(float(values[0, j]), 4),
                "direction": "raises risk" if values[0, j] > 0 else "lowers risk",
            }
        )
    return out


def global_importance(bundle: dict, frame: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    """Mean absolute SHAP value per feature over ``frame``, highest first."""
    values, _, names = shap_values(bundle, frame)
    table = pd.DataFrame(
        {
            "feature": [readable_feature_name(n) for n in names],
            "mean_abs_shap": np.abs(values).mean(axis=0),
            "mean_shap": values.mean(axis=0),
        }
    )
    return table.sort_values("mean_abs_shap", ascending=False).head(top_k).reset_index(drop=True)


def plot_global_importance(table: pd.DataFrame, model_name: str, path: Path) -> Path:
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [ORANGE if v > 0 else BLUE for v in t["mean_shap"]]
    ax.barh(t["feature"], t["mean_abs_shap"], color=colors, height=0.65)
    ax.set_xlabel("Mean |SHAP value| (average impact on the model output)", fontsize=9, color=INK_2)
    ax.set_title(
        f"What drives {model_name}'s relief-risk scores",
        loc="left",
        fontsize=12,
        fontweight="bold",
        color=INK,
        pad=22,
    )
    ax.text(
        0,
        1.02,
        "Validation sample. Orange: raises risk on average; blue: lowers it",
        transform=ax.transAxes,
        fontsize=9,
        color=INK_2,
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
