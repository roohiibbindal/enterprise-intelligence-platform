"""Feature transformers for the relief-risk models.

Every transformer is fitted on the training split only, inside a scikit-learn pipeline,
so vocabulary, category lists and scaling never see validation or test data.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from eip.config import MLConfig
from eip.features.text import NarrativeStats, fill_missing_categories, preprocess_for_tfidf

TEXT_COLUMN = "narrative"
CATEGORICAL_COLUMNS = ["product", "sub_product", "issue", "sub_issue", "state"]
COMPANY_COLUMN = "company"
STATS_COLUMNS = [
    "narrative",
    "word_count",
    "redaction_count",
    "tag_older_american",
    "tag_servicemember",
]
# Everything a caller must supply to score a complaint. Known at intake time only.
INPUT_COLUMNS = sorted({TEXT_COLUMN, COMPANY_COLUMN, *CATEGORICAL_COLUMNS, *STATS_COLUMNS})

FeatureKind = Literal["linear", "tree", "categorical_only"]


def _categorical(min_count: int, max_categories: int | None = None) -> Pipeline:
    return Pipeline(
        [
            (
                "fill",
                FunctionTransformer(fill_missing_categories, feature_names_out="one-to-one"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_count,
                    max_categories=max_categories,
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )


def build_features(cfg: MLConfig, kind: FeatureKind) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer producing one sparse feature matrix.

    * ``categorical_only``: intake categories and company. Used as an ablation to show
      what the narrative adds.
    * ``linear``: + wide TF-IDF vocabulary + narrative statistics.
    * ``tree``: + small TF-IDF vocabulary + narrative statistics.
    """
    transformers = [
        ("cat", _categorical(cfg.min_category_count), CATEGORICAL_COLUMNS),
        (
            "company",
            # +1 slot for the "infrequent" bucket that collects every other company.
            _categorical(
                cfg.min_category_count,
                max_categories=None if cfg.top_company_count is None else cfg.top_company_count + 1,
            ),
            [COMPANY_COLUMN],
        ),
    ]
    if kind != "categorical_only":
        max_features = (
            cfg.tfidf.linear_max_features if kind == "linear" else cfg.tfidf.tree_max_features
        )
        tfidf = TfidfVectorizer(
            preprocessor=preprocess_for_tfidf,
            ngram_range=(1, cfg.tfidf.ngram_max),
            min_df=cfg.tfidf.min_df,
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        stats = Pipeline([("stats", NarrativeStats()), ("scale", StandardScaler())])
        transformers += [("text", tfidf, TEXT_COLUMN), ("stats", stats, STATS_COLUMNS)]
    return ColumnTransformer(transformers, sparse_threshold=1.0)


def readable_feature_name(name: str) -> str:
    """Turn sklearn's generated names into labels a person can read.

    ``text__late fee`` -> ``word: "late fee"``; ``cat__product_Credit card`` ->
    ``product = Credit card``; ``company__company_infrequent_sklearn`` -> ``company = other``.
    """
    block, _, rest = name.partition("__")
    if block == "text":
        return f'word: "{rest}"'
    if block == "stats":
        return rest.replace("_", " ")
    if block in {"cat", "company"}:
        for column in [*CATEGORICAL_COLUMNS, COMPANY_COLUMN]:
            if rest.startswith(column + "_"):
                value = rest[len(column) + 1 :]
                value = "other" if value == "infrequent_sklearn" else value
                return f"{column.replace('_', ' ')} = {value}"
    return name
