"""Tests for the embedding cache, using a fake encoder (no model download)."""

from __future__ import annotations

import numpy as np

from eip.config import get_config
from eip.embeddings import encoder as enc
from tests.conftest import processed_frame


class FakeEncoder:
    def __init__(self):
        self.calls: list[int] = []

    def encode(self, texts, **kwargs):
        self.calls.append(len(texts))
        # Deterministic vector per text so cached and fresh values can be compared.
        return np.array([[len(t) % 7, len(t) % 5, 1.0] for t in texts], dtype=np.float32)


def cfg_in(tmp_path):
    base = get_config()
    return base.model_copy(
        update={"paths": base.paths.model_copy(update={"artifacts_dir": tmp_path})}
    )


def test_cache_encodes_each_narrative_once(tmp_path, monkeypatch):
    monkeypatch.setattr(enc, "_PART_ROWS", 7)  # force several part files
    cfg = cfg_in(tmp_path)
    frame = processed_frame(20, "2025-09-01", seed=31)
    frame = __import__("pandas").concat([frame, frame.iloc[:5]], ignore_index=True)  # repeats

    fake = FakeEncoder()
    first = enc.embed_narratives(cfg, frame, encoder=fake)
    assert first.shape == (25, 3)
    assert sum(fake.calls) == 20  # duplicates are encoded once
    assert len(list(enc.cache_dir(cfg).glob("part_*.npz"))) == 3

    again = FakeEncoder()
    second = enc.embed_narratives(cfg, frame, encoder=again)
    assert again.calls == []  # everything served from disk
    np.testing.assert_allclose(first, second)


def test_cache_resumes_with_only_new_rows(tmp_path):
    cfg = cfg_in(tmp_path)
    old = processed_frame(10, "2025-09-01", seed=32)
    enc.embed_narratives(cfg, old, encoder=FakeEncoder())
    new = processed_frame(4, "2026-03-01", seed=33)
    fake = FakeEncoder()
    out = enc.embed_narratives(cfg, __import__("pandas").concat([old, new]), encoder=fake)
    assert sum(fake.calls) == 4
    assert out.shape == (14, 3)
