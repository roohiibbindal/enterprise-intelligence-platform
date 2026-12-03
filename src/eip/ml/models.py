"""Candidate models for relief-risk prediction and their search spaces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lightgbm import LGBMClassifier
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from eip.features.build import FeatureKind


@dataclass(frozen=True)
class ModelSpec:
    """How to build one candidate model and which hyperparameters to search."""

    name: str
    description: str
    feature_kind: FeatureKind
    make: Callable[[int, int], Any]  # (random_seed, n_jobs) -> unfitted estimator
    param_space: dict[str, Any] = field(default_factory=dict)
    search_key: str | None = None  # key in ml.search_iterations; None = no search
    early_stopping: bool = False  # LightGBM stops adding trees when validation stops improving


def _logreg(seed: int, n_jobs: int) -> LogisticRegression:
    # liblinear is fast and stable for sparse, high-dimensional text features.
    return LogisticRegression(solver="liblinear", max_iter=2000, random_state=seed)


LOGREG_SPACE = {"C": loguniform(0.05, 20), "class_weight": [None, "balanced"]}

MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="baseline_prior",
        description="Always predicts the training relief rate (floor every model must beat)",
        feature_kind="categorical_only",
        make=lambda seed, n_jobs: DummyClassifier(strategy="prior"),
    ),
    ModelSpec(
        name="logreg_categorical",
        description="Logistic regression on intake categories and company only (no text)",
        feature_kind="categorical_only",
        make=_logreg,
        param_space=LOGREG_SPACE,
        search_key="logreg",
    ),
    ModelSpec(
        name="logreg",
        description="Logistic regression on TF-IDF text + categories + narrative stats",
        feature_kind="linear",
        make=_logreg,
        param_space=LOGREG_SPACE,
        search_key="logreg",
    ),
    ModelSpec(
        name="random_forest",
        description="Random forest on a compact TF-IDF vocabulary + categories + stats",
        feature_kind="tree",
        make=lambda seed, n_jobs: RandomForestClassifier(
            n_estimators=200, n_jobs=n_jobs, random_state=seed
        ),
        # Narrowed after the first full run: min_samples_leaf=1 took about 5 min per fit,
        # and log2 features scored lowest on validation (see docs/milestone_04_ml.md).
        param_space={
            "max_depth": [40, None],
            "min_samples_leaf": [3, 10],
            "max_features": ["sqrt"],
            "class_weight": [None, "balanced_subsample"],
        },
        search_key="random_forest",
    ),
    ModelSpec(
        name="lightgbm",
        description="Gradient-boosted trees on a compact TF-IDF vocabulary + categories + stats",
        feature_kind="tree",
        make=lambda seed, n_jobs: LGBMClassifier(
            n_estimators=2000,
            subsample_freq=1,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
            # Early stopping watches validation PR-AUC, the same metric used to pick models.
            metric="average_precision",
        ),
        param_space={
            "num_leaves": [15, 31, 63, 127],
            "learning_rate": loguniform(0.02, 0.2),
            "min_child_samples": [20, 50, 100, 200],
            "colsample_bytree": [0.3, 0.5, 0.8],
            "subsample": [0.7, 0.9, 1.0],
            "reg_lambda": [0.0, 1.0, 5.0, 10.0],
            "scale_pos_weight": [1.0, 2.0, 4.0],
        },
        search_key="lightgbm",
        early_stopping=True,
    ),
)


def get_spec(name: str) -> ModelSpec:
    for spec in MODEL_SPECS:
        if spec.name == name:
            return spec
    raise KeyError(f"Unknown model '{name}'. Known: {[s.name for s in MODEL_SPECS]}")
