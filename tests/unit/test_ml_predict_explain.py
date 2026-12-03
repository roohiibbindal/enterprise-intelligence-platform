"""Tests for eip.ml.predict and eip.ml.explain using small fitted pipelines."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from eip.config import get_config
from eip.exceptions import DataValidationError, ModelNotFoundError
from eip.features.build import build_features
from eip.ml.explain import top_contributions
from eip.ml.predict import load_bundle, predict_one, prepare_records
from tests.conftest import processed_frame


def make_bundle(model, kind: str) -> dict:
    ml = get_config().ml.model_copy(update={"min_category_count": 1, "top_company_count": 3})
    ml.tfidf.min_df = 1
    train = processed_frame(300, "2025-09-01", seed=3)
    features = build_features(ml, kind)
    X = features.fit_transform(train)  # noqa: N806
    model.fit(X, train["target_relief"].astype(int))
    return {
        "pipeline": Pipeline([("features", features), ("model", model)]),
        "threshold": 0.3,
        "model_name": type(model).__name__,
        "feature_means": np.asarray(X.mean(axis=0)).ravel(),
    }


RECORD = {
    "narrative": "Please refund the {$40.00} fee charged to my account by XXXX.",
    "product": "Credit card",
    "company": "BANK A",
    "issue": "Fees",
}


def test_prepare_records_derives_fields_and_fills_optionals():
    frame = prepare_records([RECORD])
    row = frame.iloc[0]
    assert row["word_count"] == 11
    assert row["redaction_count"] == 1
    assert not row["tag_servicemember"]
    assert row["state"] is None or str(row["state"]) == "<NA>"


@pytest.mark.parametrize("missing", ["narrative", "product"])
def test_prepare_records_requires_fields(missing):
    with pytest.raises(DataValidationError, match=missing):
        prepare_records([{**RECORD, missing: "  "}])


def test_predict_one_roundtrip_through_joblib(tmp_path):
    bundle = make_bundle(LogisticRegression(max_iter=500), "linear")
    path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, path)
    result = predict_one(load_bundle(path), RECORD)
    assert 0.0 <= result.probability <= 1.0
    assert result.flagged == (result.probability >= 0.3)


def test_refund_language_scores_higher():
    bundle = make_bundle(LogisticRegression(max_iter=500), "linear")
    plain = {**RECORD, "narrative": "The letter explained the policy for my account."}
    assert predict_one(bundle, RECORD).probability > predict_one(bundle, plain).probability


def test_missing_model_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_bundle(tmp_path / "nope.joblib")


@pytest.mark.parametrize(
    ("model", "kind"),
    [
        (LogisticRegression(max_iter=500), "linear"),
        (LGBMClassifier(n_estimators=30, min_child_samples=5, verbose=-1), "tree"),
    ],
)
def test_top_contributions_are_readable(model, kind):
    bundle = make_bundle(model, kind)
    contributions = top_contributions(bundle, prepare_records([RECORD]), top_k=5)
    assert len(contributions) == 5
    assert all(c["direction"] in {"raises risk", "lowers risk"} for c in contributions)
    # In the fixture, relief depends on refund language (with a dollar amount and the
    # "Fees" issue); non-relief rows use "letter explained the policy". One of those
    # signals, present or absent, must lead the explanation.
    signals = (
        'word: "refund',
        'word: "please',
        'word: "explained',
        'word: "letter',
        'word: "policy',
        "amount count",
        "log max amount",
        "issue = Fees",
        "issue ≠ Communication",
    )
    assert any(c["feature"].startswith(signals) for c in contributions)
