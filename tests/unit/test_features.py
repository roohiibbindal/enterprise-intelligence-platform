"""Tests for eip.features: text preprocessing, narrative stats, feature transformers."""

from __future__ import annotations

import pandas as pd
import pytest

from eip.config import get_config
from eip.features.build import build_features, readable_feature_name
from eip.features.text import NarrativeStats, parse_amounts, preprocess_for_tfidf
from tests.conftest import processed_frame


def test_preprocess_replaces_amounts_and_redactions():
    out = preprocess_for_tfidf("Charged {$1,200.50} on XX/XX/XXXX by XXXX Bank")
    assert "moneyamount" in out
    assert out.count("redacted") == 2
    assert "xxxx" not in out
    assert out == out.lower()


def test_parse_amounts():
    assert parse_amounts("paid {$1,200.50} then {$40.00}, not $5") == [1200.5, 40.0]
    assert parse_amounts("no money here") == []


def test_narrative_stats_values():
    frame = pd.DataFrame(
        {
            "narrative": ["fee {$100.00} and {$300.00}", "plain text"],
            "word_count": [4, 2],
            "redaction_count": [2, 0],
            "tag_older_american": [True, False],
            "tag_servicemember": [False, pd.NA],
        }
    )
    out = NarrativeStats().fit(frame).transform(frame)
    assert out.shape == (2, 6)
    assert out[0, 1] == pytest.approx(0.5)  # 2 redactions / 4 words
    assert out[0, 2] == 2 and out[1, 2] == 0  # amount counts
    assert out[0, 4] == 1 and out[1, 5] == 0  # tags, missing treated as False


@pytest.mark.parametrize("kind", ["categorical_only", "tree", "linear"])
def test_build_features_fit_and_handle_unseen_values(kind):
    ml = get_config().ml.model_copy(update={"min_category_count": 1, "top_company_count": 2})
    ml.tfidf.min_df = 1
    train = processed_frame(60, "2025-09-01", seed=1)
    transformer = build_features(ml, kind)
    X = transformer.fit_transform(train)  # noqa: N806
    new = processed_frame(5, "2026-03-01", seed=2)
    new.loc[0, "company"] = "A COMPANY NEVER SEEN IN TRAINING"
    new.loc[1, "product"] = pd.NA
    X_new = transformer.transform(new)  # noqa: N806
    assert X.shape[1] == X_new.shape[1]
    names = transformer.get_feature_names_out()
    assert any(n.startswith("text__") for n in names) == (kind != "categorical_only")


@pytest.mark.parametrize(
    ("raw", "readable"),
    [
        ("text__late fee", 'word: "late fee"'),
        ("cat__product_Credit card", "product = Credit card"),
        ("cat__sub_issue_missing", "sub issue = missing"),
        ("company__company_infrequent_sklearn", "company = other"),
        ("stats__log_word_count", "log word count"),
    ],
)
def test_readable_feature_names(raw, readable):
    assert readable_feature_name(raw) == readable
