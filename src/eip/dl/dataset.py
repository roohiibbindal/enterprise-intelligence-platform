"""Turn processed complaints into the tensors the PyTorch model consumes.

``DLPreprocessor`` is fitted on the TRAIN split only (vocabulary, IDF weights,
category indices, numeric scaling) and is saved with the model, so prediction applies
exactly the transformation used in training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from eip.config import DLConfig, MLConfig
from eip.features.build import CATEGORICAL_COLUMNS, COMPANY_COLUMN, STATS_COLUMNS
from eip.features.text import NarrativeStats, preprocess_for_tfidf

CATEGORY_COLUMNS = [*CATEGORICAL_COLUMNS, COMPANY_COLUMN]


@dataclass
class DLInputs:
    """Model inputs for N complaints, kept as arrays (batched later)."""

    text: sparse.csr_matrix  # TF-IDF weights over the vocabulary, shape (N, V)
    categories: np.ndarray  # int64 category indices, shape (N, C); 0 = rare/unknown/missing
    numeric: np.ndarray  # float32 scaled narrative statistics, shape (N, K)
    sentence: np.ndarray | None = None  # float32 frozen sentence embeddings (N, D) or None

    def __len__(self) -> int:
        return self.numeric.shape[0]


class DLPreprocessor:
    """Fitted transformation from a processed DataFrame to ``DLInputs``."""

    def __init__(self, dl: DLConfig, ml: MLConfig) -> None:
        self.vectorizer = TfidfVectorizer(
            preprocessor=preprocess_for_tfidf,
            ngram_range=(1, ml.tfidf.ngram_max),
            min_df=ml.tfidf.min_df,
            max_features=dl.vocab_max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.min_category_count = ml.min_category_count
        self.top_company_count = ml.top_company_count  # same company rule as Milestone 4
        self.stats = NarrativeStats()
        self.scaler = StandardScaler()
        self.category_maps: dict[str, dict[str, int]] = {}

    def fit(self, frame: pd.DataFrame) -> DLPreprocessor:
        self.vectorizer.fit(frame["narrative"])
        for col in CATEGORY_COLUMNS:
            counts = frame[col].dropna().astype(str).value_counts()
            kept = counts.index[counts >= self.min_category_count]
            if col == COMPANY_COLUMN and self.top_company_count is not None:
                kept = kept[: self.top_company_count]
            # Index 0 is shared by missing, rare and never-seen values.
            self.category_maps[col] = {value: i + 1 for i, value in enumerate(kept)}
        self.scaler.fit(self.stats.transform(frame[STATS_COLUMNS]))
        return self

    @property
    def vocab_size(self) -> int:
        return len(self.vectorizer.vocabulary_)

    @property
    def category_cardinalities(self) -> list[int]:
        return [len(self.category_maps[c]) + 1 for c in CATEGORY_COLUMNS]

    def transform(self, frame: pd.DataFrame, sentence: np.ndarray | None = None) -> DLInputs:
        categories = np.column_stack(
            [
                frame[col].astype("object").map(self.category_maps[col]).fillna(0).to_numpy()
                for col in CATEGORY_COLUMNS
            ]
        ).astype(np.int64)
        numeric = self.scaler.transform(self.stats.transform(frame[STATS_COLUMNS]))
        return DLInputs(
            text=self.vectorizer.transform(frame["narrative"]).tocsr(),
            categories=categories,
            numeric=numeric.astype(np.float32),
            sentence=None if sentence is None else sentence.astype(np.float32),
        )


def make_batch(inputs: DLInputs, idx: np.ndarray) -> dict[str, torch.Tensor]:
    """Slice rows ``idx`` into tensors for one forward pass.

    The sparse TF-IDF rows become EmbeddingBag inputs: the vocabulary ids of all words
    in the batch (``token_ids``), where each complaint starts (``offsets``), and the
    TF-IDF weight of each word (``weights``).
    """
    rows = inputs.text[idx]
    batch = {
        "token_ids": torch.from_numpy(rows.indices.astype(np.int64)),
        "offsets": torch.from_numpy(rows.indptr[:-1].astype(np.int64)),
        "weights": torch.from_numpy(rows.data.astype(np.float32)),
        "categories": torch.from_numpy(inputs.categories[idx]),
        "numeric": torch.from_numpy(inputs.numeric[idx]),
    }
    if inputs.sentence is not None:
        batch["sentence"] = torch.from_numpy(inputs.sentence[idx])
    return batch
