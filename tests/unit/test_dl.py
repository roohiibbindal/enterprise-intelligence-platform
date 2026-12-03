"""Tests for eip.dl: preprocessing, batching, network, training loop, checkpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score

from eip.config import get_config
from eip.dl.dataset import CATEGORY_COLUMNS, DLPreprocessor, make_batch
from eip.dl.model import ReliefNet, embedding_dim
from eip.dl.train import fit_model, predict_scores
from tests.conftest import processed_frame


def small_cfg(tmp_path, **dl_overrides):
    base = get_config()
    ml = base.ml.model_copy(update={"min_category_count": 1})
    ml.tfidf.min_df = 1
    dl = base.dl.model_copy(
        update={"max_epochs": 4, "batch_size": 64, "vocab_max_features": 500, **dl_overrides}
    )
    paths = base.paths.model_copy(update={"artifacts_dir": tmp_path / "artifacts"})
    return base.model_copy(update={"ml": ml, "dl": dl, "paths": paths})


@pytest.fixture
def prepared(tmp_path):
    cfg = small_cfg(tmp_path)
    train = processed_frame(600, "2025-09-01", seed=21)
    val = processed_frame(300, "2026-03-01", seed=22)
    pre = DLPreprocessor(cfg.dl, cfg.ml).fit(train)
    y_tr = train["target_relief"].astype(int).to_numpy()
    y_va = val["target_relief"].astype(int).to_numpy()
    return cfg, pre, (pre.transform(train), y_tr), (pre.transform(val), y_va)


def make_model(cfg, pre, sentence_dim=0):
    return ReliefNet(
        vocab_size=pre.vocab_size,
        text_dim=8,
        category_cardinalities=pre.category_cardinalities,
        category_max_dim=4,
        n_numeric=6,
        hidden_sizes=[16],
        dropout=0.1,
        sentence_dim=sentence_dim,
    )


def test_embedding_dim_rule():
    assert embedding_dim(3, 16) == 2
    assert embedding_dim(11, 16) == 6
    assert embedding_dim(500, 16) == 16


def test_preprocessor_maps_unknown_categories_to_zero(prepared):
    cfg, pre, _, _ = prepared
    new = processed_frame(3, "2026-05-01", seed=23)
    new.loc[0, "company"] = "NEVER SEEN"
    new.loc[1, "product"] = pd.NA
    inputs = pre.transform(new)
    company_col = CATEGORY_COLUMNS.index("company")
    product_col = CATEGORY_COLUMNS.index("product")
    assert inputs.categories[0, company_col] == 0
    assert inputs.categories[1, product_col] == 0
    assert inputs.text.shape[1] == pre.vocab_size  # vocabulary fixed at fit time
    assert inputs.numeric.dtype == np.float32


def test_make_batch_offsets_match_rows(prepared):
    _, _, (x_tr, _), _ = prepared
    idx = np.array([3, 0, 7])
    batch = make_batch(x_tr, idx)
    lengths = [x_tr.text[i].nnz for i in idx]
    assert batch["offsets"].tolist() == [0, lengths[0], lengths[0] + lengths[1]]
    assert batch["token_ids"].shape[0] == sum(lengths) == batch["weights"].shape[0]


@pytest.mark.parametrize("sentence_dim", [0, 5])
def test_forward_shape(prepared, sentence_dim):
    cfg, pre, (x_tr, _), _ = prepared
    if sentence_dim:
        x_tr.sentence = np.random.default_rng(0).random((len(x_tr), 5), dtype=np.float32)
    model = make_model(cfg, pre, sentence_dim)
    logits = model(make_batch(x_tr, np.arange(10)))
    assert logits.shape == (10,)


def test_training_learns_and_checkpoints(prepared, tmp_path):
    cfg, pre, train, val = prepared
    torch.manual_seed(0)
    model = make_model(cfg, pre)
    history, best_epoch = fit_model(cfg, model, train, val, tmp_path / "run")
    assert 1 <= len(history) <= cfg.dl.max_epochs
    assert (tmp_path / "run" / "checkpoint_best.pt").is_file()
    assert (tmp_path / "run" / "checkpoint_last.pt").is_file()
    score = average_precision_score(val[1], predict_scores(model, val[0]))
    assert score > val[1].mean() + 0.1  # clearly better than a random ranking
    assert history[best_epoch]["val_pr_auc"] == max(h["val_pr_auc"] for h in history)


def test_resume_continues_from_last_epoch(prepared, tmp_path):
    cfg, pre, train, val = prepared
    short = cfg.model_copy(
        update={"dl": cfg.dl.model_copy(update={"max_epochs": 2, "early_stopping_patience": 9})}
    )
    first, _ = fit_model(short, make_model(cfg, pre), train, val, tmp_path / "run")
    longer = cfg.model_copy(
        update={"dl": cfg.dl.model_copy(update={"max_epochs": 4, "early_stopping_patience": 9})}
    )
    resumed, _ = fit_model(longer, make_model(cfg, pre), train, val, tmp_path / "run", resume=True)
    assert [h["epoch"] for h in first] == [1, 2]
    assert [h["epoch"] for h in resumed] == [1, 2, 3, 4]
    assert resumed[:2] == first  # history carried over, not recomputed
