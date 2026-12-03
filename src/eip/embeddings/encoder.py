"""Sentence-Transformer encoder with a resumable on-disk cache.

Encoding narratives on a CPU is slow (measured: about 59 narratives/s at 128 tokens on 2
cores), so every vector is stored on disk keyed by the narrative's hash and computed
only once. The cache is written in parts as encoding progresses: if the run is stopped,
the next run continues where it left off.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from eip.config import AppConfig

logger = logging.getLogger(__name__)

_PART_ROWS = 4096  # narratives per cache part file


def cache_dir(cfg: AppConfig) -> Path:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", cfg.dl.sentence_model.split("/")[-1]).strip("-")
    return cfg.paths.artifacts_dir / "embeddings" / f"{slug}-{cfg.dl.sentence_max_seq_length}"


def load_encoder(cfg: AppConfig):
    """Load the sentence model on CPU (downloaded once, then read from the local cache)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cfg.dl.sentence_model, device="cpu")
    model.max_seq_length = cfg.dl.sentence_max_seq_length
    return model


def _load_cache(directory: Path) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    for part in sorted(directory.glob("part_*.npz")):
        with np.load(part, allow_pickle=False) as data:
            cache.update(zip(data["hashes"].tolist(), data["vectors"], strict=True))
    return cache


def embed_narratives(cfg: AppConfig, frame: pd.DataFrame, encoder=None) -> np.ndarray:
    """Return one normalized embedding per row of ``frame`` (row order kept).

    Uses ``narrative_hash`` as the cache key, so the same narrative is never encoded
    twice, across splits or across runs.
    """
    directory = cache_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    cache = _load_cache(directory)

    unique = frame.drop_duplicates("narrative_hash")
    todo = unique.loc[~unique["narrative_hash"].isin(cache.keys())]
    if len(todo):
        encoder = encoder or load_encoder(cfg)
        next_part = len(list(directory.glob("part_*.npz")))
        logger.info("Encoding %d new narratives (%d already cached)", len(todo), len(cache))
        start = time.perf_counter()
        for begin in range(0, len(todo), _PART_ROWS):
            block = todo.iloc[begin : begin + _PART_ROWS]
            vectors = encoder.encode(
                block["narrative"].tolist(),
                batch_size=cfg.dl.embed_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float16)  # half precision halves the cache size; ample for features
            hashes = block["narrative_hash"].to_numpy(dtype=str)
            np.savez(directory / f"part_{next_part:05d}.npz", hashes=hashes, vectors=vectors)
            next_part += 1
            cache.update(zip(hashes.tolist(), vectors, strict=True))
            done = min(begin + _PART_ROWS, len(todo))
            rate = done / (time.perf_counter() - start)
            logger.info(
                "  %d/%d encoded (%.0f/s, about %.0f min left)",
                done,
                len(todo),
                rate,
                (len(todo) - done) / rate / 60,
            )
    return np.stack([cache[h] for h in frame["narrative_hash"]]).astype(np.float32)


class TextEmbedder:
    """Sentence-Transformer for documents and questions (RAG), loaded on first use.

    Some retrieval models (bge) expect an instruction in front of questions but not in
    front of documents; ``query_prefix`` holds it.
    """

    def __init__(self, model_name: str, query_prefix: str = "", batch_size: int = 32) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    @property
    def max_tokens(self) -> int:
        return int(self.model.max_seq_length)

    def token_length(self, text: str) -> int:
        """Number of model tokens in ``text`` (without the special tokens)."""
        tokenizer = self.model.tokenizer
        return len(tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            [self.query_prefix + text], normalize_embeddings=True, show_progress_bar=False
        )[0].astype(np.float32)
