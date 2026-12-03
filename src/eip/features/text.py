"""Narrative text helpers shared by the ML (Milestone 4) and NLP (Milestone 6) features.

Functions here are module-level (not lambdas) so fitted pipelines can be pickled and
loaded again in the API process.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# CFPB writes amounts as {$1,200.00} and redacts names, dates and numbers with runs of X,
# including dates like XX/XX/XXXX.
AMOUNT_PATTERN = re.compile(r"\{\$([0-9][0-9,]*(?:\.[0-9]+)?)\}")
REDACTION_PATTERN = re.compile(r"X{2,}(?:/X{2,})*")


def preprocess_for_tfidf(text: str) -> str:
    """Lowercase text with amounts and redactions replaced by single placeholder words.

    Without this, every distinct amount ("{$120.00}") would become its own useless
    vocabulary entry, and "xxxx" would be one of the most frequent "words".
    """
    text = AMOUNT_PATTERN.sub(" moneyamount ", text)
    text = REDACTION_PATTERN.sub(" redacted ", text)
    return text.lower()


def parse_amounts(text: str) -> list[float]:
    """All dollar amounts written in CFPB's {$...} format, as floats."""
    return [float(m.replace(",", "")) for m in AMOUNT_PATTERN.findall(text)]


def fill_missing_categories(frame: pd.DataFrame) -> np.ndarray:
    """Categoricals as plain strings with missing values as "missing" (for OneHotEncoder)."""
    return frame.astype("object").where(frame.notna(), "missing").to_numpy()


class NarrativeStats(BaseEstimator, TransformerMixin):
    """Numeric features about a narrative: length, redaction density, amounts, tags.

    Stateless (nothing is learned in ``fit``), so it cannot leak information between
    splits.
    """

    feature_names = (
        "log_word_count",
        "redaction_ratio",
        "amount_count",
        "log_max_amount",
        "tag_older_american",
        "tag_servicemember",
    )

    def fit(self, X: pd.DataFrame, y=None) -> NarrativeStats:  # noqa: N803 - sklearn API
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803 - sklearn API
        words = X["word_count"].to_numpy(dtype=float)
        # Plain Python lists: pandas would store per-row lists as arrays, which is slower.
        amounts = [parse_amounts(str(text)) for text in X["narrative"]]
        amount_count = np.array([len(a) for a in amounts], dtype=float)
        max_amount = np.array([max(a) if a else 0.0 for a in amounts], dtype=float)
        return np.column_stack(
            [
                np.log1p(words),
                X["redaction_count"].to_numpy(dtype=float) / np.maximum(words, 1.0),
                amount_count,
                np.log1p(max_amount),
                X["tag_older_american"].fillna(False).to_numpy(dtype=float),
                X["tag_servicemember"].fillna(False).to_numpy(dtype=float),
            ]
        )

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names, dtype=object)
