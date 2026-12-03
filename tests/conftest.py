"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from eip.config import get_config, get_settings

# Environment variables that Settings reads; cleared so a developer's real .env or shell
# never changes test outcomes.
_SETTINGS_ENV_VARS = [
    "EIP_ENV",
    "LOG_LEVEL",
    "LLM_PROVIDER",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_TIMEOUT_SECONDS",
    "MLFLOW_TRACKING_URI",
    "API_HOST",
    "API_PORT",
    "API_URL",
]


@pytest.fixture(autouse=True)
def _isolate_settings(monkeypatch: pytest.MonkeyPatch):
    for name in _SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    get_config.cache_clear()
    get_settings.cache_clear()
    yield
    get_config.cache_clear()
    get_settings.cache_clear()


# ------------------------------------------------------------------------------------
# Data-pipeline fixtures: tiny CSV-in-ZIP files in the CFPB export format.
# The rows are hand-written test fixtures, not real complaints.
# ------------------------------------------------------------------------------------
def raw_row(**overrides) -> dict:
    """One raw export row with sensible defaults; override any column by raw name."""
    row = {
        "Date received": "2026-03-02",
        "Product": "Credit card",
        "Sub-product": "General-purpose credit card or charge card",
        "Issue": "Problem with a purchase shown on your statement",
        "Sub-issue": "Credit card company isn't resolving a dispute",
        "Consumer complaint narrative": "I disputed a charge of {$120.00} and the bank never "
        "answered my letters about the refund.",
        "Company public response": "",
        "Company": "EXAMPLE BANK",
        "State": "CA",
        "ZIP code": "94110",
        "Tags": "",
        "Submitted via": "Web",
        "Date sent to company": "2026-03-02",
        "Company response to consumer": "Closed with explanation",
        "Timely response?": "Yes",
        "Complaint ID": "1000001",
    }
    row.update(overrides)
    return row


def write_raw_zip(path, rows: list[dict], csv_name: str | None = None, extra_csv: bool = False):
    """Write ``rows`` as a single-CSV ZIP like the CFPB archive exports."""
    import io
    import zipfile

    import pandas as pd

    from eip.data.schema import RAW_COLUMNS

    frame = pd.DataFrame(rows, columns=list(RAW_COLUMNS))
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name or path.with_suffix(".csv").name, buffer.getvalue())
        if extra_csv:
            zf.writestr("second.csv", buffer.getvalue())
    return path


# ------------------------------------------------------------------------------------
# ML fixtures: synthetic processed-format rows. Relief is made more likely when the
# narrative mentions a refund, so models have a learnable (but noisy) signal.
# ------------------------------------------------------------------------------------
def processed_frame(n: int, start: str, seed: int = 0):
    import numpy as np
    import pandas as pd

    from eip.data.clean import narrative_hash
    from eip.data.schema import PROCESSED_COLUMNS

    rng = np.random.default_rng(seed)
    products = ["Credit card", "Debt collection", "Mortgage"]
    companies = ["BANK A", "BANK B", "COLLECTOR C", "LENDER D"]
    dates = pd.date_range(start, periods=n, freq="h")
    rows = []
    for i in range(n):
        refund = rng.random() < 0.4
        words = ["my", "account", "was", "charged", "a", "fee", "XXXX"]
        if refund:
            words += ["please", "refund", "the", "{$40.00}", "charge"]
        else:
            words += ["the", "letter", "explained", "the", "policy"]
        text = " ".join(rng.permutation(words).tolist()) + f" case {seed}-{i}"
        relief = int(rng.random() < (0.6 if refund else 0.1))
        rows.append(
            {
                "complaint_id": seed * 100_000 + i,
                "date_received": dates[i],
                "month": dates[i].strftime("%Y-%m"),
                "product": products[i % 3],
                "sub_product": pd.NA,
                "issue": "Fees" if refund else "Communication",
                "sub_issue": pd.NA,
                "company": companies[i % 4],
                "state": "CA",
                "tag_older_american": bool(i % 7 == 0),
                "tag_servicemember": False,
                "narrative": text,
                "narrative_hash": narrative_hash(text),
                "word_count": len(text.split()),
                "redaction_count": 1,
                "company_response": "Closed with monetary relief"
                if relief
                else "Closed with explanation",
                "target_relief": relief,
                "split": None,
            }
        )
    frame = pd.DataFrame(rows)[list(PROCESSED_COLUMNS)]
    frame["target_relief"] = frame["target_relief"].astype("Int8")
    return frame


def small_ml_config(tmp_path, base):
    """AppConfig pointing at tmp folders, with tiny search budgets for fast tests."""
    paths = base.paths.model_copy(
        update={n: tmp_path / n for n in ("processed_dir", "artifacts_dir", "reports_dir")}
    )
    tfidf = base.ml.tfidf.model_copy(update={"min_df": 1, "tree_max_features": 50})
    ml = base.ml.model_copy(
        update={
            "search_iterations": {"logreg": 2, "random_forest": 1, "lightgbm": 2},
            "shap_sample_rows": 50,
            "min_category_count": 1,
            "top_company_count": 3,
            "tfidf": tfidf,
            "n_jobs": 1,
            "experiment_name": "test-relief",
            "registered_model_name": "test-relief",
        }
    )
    return base.model_copy(update={"paths": paths, "ml": ml})


# ------------------------------------------------------------------------------------
# Retrieval fixtures: small real documents generated on the fly, and a fake embedder
# (deterministic bag-of-words vectors) so tests need no model download.
# ------------------------------------------------------------------------------------
def make_pdf(path, pages: list[str]):
    """Write a real PDF with one text block per page (via matplotlib, already a dependency)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        for body in pages:
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.05, 0.95, body, fontsize=10, va="top", wrap=True)
            pdf.savefig(fig)
            plt.close(fig)
    return path


class FakeEmbedder:
    """Hashing bag-of-words embedder with the TextEmbedder interface."""

    max_tokens = 64

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.model_name = "fake-embedder"

    def token_length(self, text: str) -> int:
        return len(text.split())

    def _vec(self, text: str):
        import hashlib

        import numpy as np

        v = np.zeros(self.dim, dtype=np.float32)
        for word in text.lower().split():
            word = word.strip(".,;:?!()")
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        import numpy as np

        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)
