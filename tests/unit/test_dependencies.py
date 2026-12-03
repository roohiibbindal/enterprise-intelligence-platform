"""Smoke tests: the pinned third-party stack imports and its core pieces work.

Marked ``smoke`` because importing torch, mlflow and chromadb takes several seconds.
Run only these with:  pytest -m smoke
Skip them with:      pytest -m "not smoke"
"""

from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.smoke

MODULES = [
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "sklearn",
    "lightgbm",
    "shap",
    "matplotlib",
    "torch",
    "sentence_transformers",
    "spacy",
    "chromadb",
    "pypdf",
    "docx",
    "fastapi",
    "uvicorn",
    "streamlit",
    "mlflow",
    "httpx",
    "yaml",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    importlib.import_module(module)


def test_torch_is_cpu_build_and_computes():
    import torch

    assert (torch.ones(3) * 2).sum().item() == 6.0
    # The +cpu wheel keeps the install small; no GPU is assumed anywhere.
    assert "+cpu" in torch.__version__ or not torch.cuda.is_available()


def test_spacy_small_model_loads():
    import spacy

    nlp = spacy.load("en_core_web_sm")
    assert "ner" in nlp.pipe_names


def test_pandas_parquet_roundtrip(tmp_path):
    import pandas as pd

    df = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})
    path = tmp_path / "x.parquet"
    df.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path), df)
