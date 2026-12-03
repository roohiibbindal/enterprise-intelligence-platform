"""Central configuration.

Two sources, two purposes:

* ``configs/config.yaml``  -> project settings that belong in Git (paths, data window,
  splits, training limits). Loaded into ``AppConfig``.
* ``.env`` / environment    -> machine-specific values and secrets (LLM provider, API key,
  ports, MLflow URI). Loaded into ``Settings``.

Both are validated with Pydantic, so a typo fails fast at startup with a clear message
instead of surfacing as a confusing error deep inside a training run.

Usage::

    from eip.config import get_config, get_settings
    cfg = get_config()          # AppConfig: cfg.paths.raw_dir, cfg.data.splits.train.start
    settings = get_settings()   # Settings: settings.llm_provider, settings.llm_api_key
"""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from eip.exceptions import ConfigError


# --------------------------------------------------------------------------------------
# Project root
# --------------------------------------------------------------------------------------
def find_project_root() -> Path:
    """Return the repository root.

    Order: the ``EIP_PROJECT_ROOT`` environment variable (used in Docker, where the package
    is installed into site-packages), otherwise the first parent of this file that contains
    ``pyproject.toml`` (works for the editable install used in VS Code).
    """
    env_root = os.environ.get("EIP_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise ConfigError(
        "Could not locate the project root (no pyproject.toml above "
        f"{Path(__file__).resolve()}). Set EIP_PROJECT_ROOT."
    )


PROJECT_ROOT = find_project_root()
CONFIG_DIR = PROJECT_ROOT / "configs"


# --------------------------------------------------------------------------------------
# YAML-backed project config
# --------------------------------------------------------------------------------------
class PathsConfig(BaseModel):
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    labels_dir: Path
    documents_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    logs_dir: Path

    def resolve_against(self, root: Path) -> PathsConfig:
        """Return a copy where every relative path is made absolute against ``root``."""
        resolved = {
            name: (value if value.is_absolute() else (root / value)).resolve()
            for name, value in self.model_dump().items()
        }
        return PathsConfig(**resolved)


class DateRange(BaseModel):
    start: date
    end: date

    @model_validator(mode="after")
    def _start_before_end(self) -> DateRange:
        if self.start > self.end:
            raise ValueError(f"start {self.start} is after end {self.end}")
        return self


class SplitsConfig(BaseModel):
    train: DateRange
    validation: DateRange
    test: DateRange
    prod_stream: DateRange

    @model_validator(mode="after")
    def _ordered_and_disjoint(self) -> SplitsConfig:
        # Leakage guard: each split must end strictly before the next one starts.
        ordered = [
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
            ("prod_stream", self.prod_stream),
        ]
        for (name_a, a), (name_b, b) in zip(ordered, ordered[1:], strict=False):
            if a.end >= b.start:
                raise ValueError(
                    f"split '{name_a}' (ends {a.end}) overlaps or touches "
                    f"'{name_b}' (starts {b.start}); time splits must not overlap"
                )
        return self


class DataConfig(BaseModel):
    archive_base_url: str
    archive_files: list[str] = Field(min_length=1)
    splits: SplitsConfig
    exclude_products: list[str] = Field(default_factory=list)
    min_informative_words: int = Field(default=5, ge=0)
    max_train_rows: int = Field(gt=0)
    csv_chunk_rows: int = Field(gt=0)
    random_seed: int = 42
    download_timeout_seconds: float = Field(default=300, gt=0)


class TfidfConfig(BaseModel):
    min_df: int = Field(default=5, ge=1)
    ngram_max: int = Field(default=2, ge=1, le=3)
    linear_max_features: int = Field(default=30000, gt=0)
    tree_max_features: int = Field(default=3000, gt=0)


class MLConfig(BaseModel):
    experiment_name: str = "relief-classifier"
    registered_model_name: str = "relief-classifier"
    target_recall: float = Field(default=0.70, gt=0, lt=1)
    top_company_count: int | None = Field(default=None, gt=0)
    min_category_count: int = Field(default=20, ge=1)
    tfidf: TfidfConfig = Field(default_factory=TfidfConfig)
    search_iterations: dict[str, int] = Field(
        default_factory=lambda: {"logreg": 6, "random_forest": 3, "lightgbm": 8}
    )
    shap_sample_rows: int = Field(default=2000, gt=0)
    n_jobs: int = -1


class DLConfig(BaseModel):
    text_encoder: Literal["learned", "minilm"] = "learned"
    sentence_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    sentence_max_seq_length: int = Field(default=128, gt=0, le=512)
    embed_batch_size: int = Field(default=64, gt=0)
    vocab_max_features: int = Field(default=30000, gt=0)
    text_embedding_dim: int = Field(default=64, gt=0)
    category_max_embedding_dim: int = Field(default=16, gt=0)
    hidden_sizes: list[int] = Field(default_factory=lambda: [256, 64], min_length=1)
    dropout: float = Field(default=0.3, ge=0, lt=1)
    batch_size: int = Field(default=512, gt=0)
    learning_rate: float = Field(default=0.002, gt=0)
    weight_decay: float = Field(default=0.0001, ge=0)
    max_epochs: int = Field(default=15, gt=0)
    early_stopping_patience: int = Field(default=3, gt=0)
    torch_threads: int = Field(default=0, ge=0)


class NLPConfig(BaseModel):
    router_experiment_name: str = "product-router"
    router_max_features: int = Field(default=30000, gt=0)
    router_c_grid: list[float] = Field(default_factory=lambda: [0.3, 1.0, 3.0, 10.0], min_length=1)
    router_class_weights: list[str | None] = Field(default_factory=lambda: [None, "balanced"])
    spacy_model: str = "en_core_web_sm"
    ner_label_sample: int = Field(default=50, gt=0)


class CorpusFile(BaseModel):
    file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RAGConfig(BaseModel):
    starter_corpus: list[CorpusFile] = Field(default_factory=list)
    starter_base_url: str = "https://files.consumerfinance.gov/f/documents/"
    chunk_tokens: int = Field(default=240, gt=20, le=510)
    chunk_overlap_tokens: int = Field(default=40, ge=0)
    min_chunk_words: int = Field(default=15, ge=1)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = ""
    embed_batch_size: int = Field(default=32, gt=0)
    top_k: int = Field(default=10, gt=0)
    rerank: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    final_k: int = Field(default=4, gt=0)

    @model_validator(mode="after")
    def _check_sizes(self) -> RAGConfig:
        if self.chunk_overlap_tokens >= self.chunk_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_tokens")
        if self.final_k > self.top_k:
            raise ValueError("final_k cannot be larger than top_k")
        return self


class LLMConfig(BaseModel):
    temperature: float = Field(default=0.0, ge=0, le=2)
    seed: int = 7
    max_tokens: int = Field(default=350, gt=0)
    context_tokens: int = Field(default=4096, ge=512)
    think: bool = False
    keep_alive: str = "10m"
    refusal_text: str = "The documents do not answer this question."


class APIConfig(BaseModel):
    max_upload_mb: int = Field(default=25, gt=0, le=200)
    max_question_chars: int = Field(default=1000, gt=10)
    max_narrative_chars: int = Field(default=20000, gt=100)
    prediction_log: str = "predictions.jsonl"


class MonitoringConfig(BaseModel):
    experiment_name: str = "monitoring"
    psi_warn: float = Field(default=0.10, gt=0)
    psi_alert: float = Field(default=0.25, gt=0)
    psi_bins: int = Field(default=10, ge=3)
    top_categories: int = Field(default=30, ge=1)
    pr_auc_drop_alert: float = Field(default=0.05, gt=0)
    calibration_gap_alert: float = Field(default=0.05, gt=0)
    company_min_rows: int = Field(default=30, ge=1)
    company_gap_alert: float = Field(default=0.25, gt=0)
    label_delay_days: int = Field(default=15, ge=0)
    min_completeness: float = Field(default=0.6, gt=0, le=1)

    @model_validator(mode="after")
    def _order(self) -> MonitoringConfig:
        if self.psi_warn >= self.psi_alert:
            raise ValueError("psi_warn must be smaller than psi_alert")
        return self


class AppConfig(BaseModel):
    paths: PathsConfig
    data: DataConfig
    ml: MLConfig = Field(default_factory=MLConfig)
    dl: DLConfig = Field(default_factory=DLConfig)
    nlp: NLPConfig = Field(default_factory=NLPConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


def load_config(path: Path | None = None, root: Path | None = None) -> AppConfig:
    """Read and validate a YAML config file. Relative paths resolve against ``root``."""
    path = path or CONFIG_DIR / "config.yaml"
    root = root or PROJECT_ROOT
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg = AppConfig.model_validate(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {path}:\n{exc}") from exc
    return cfg.model_copy(update={"paths": cfg.paths.resolve_against(root)})


# --------------------------------------------------------------------------------------
# Environment-backed settings (.env)
# --------------------------------------------------------------------------------------
class Settings(BaseSettings):
    """Machine-specific settings and secrets. Field names map to UPPER_CASE env vars."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    eip_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    llm_provider: Literal["ollama", "openai_compatible", "none"] = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen3.5:2b"
    # SecretStr keeps the key out of logs, reprs and tracebacks.
    llm_api_key: SecretStr = SecretStr("")
    llm_timeout_seconds: float = Field(default=300, gt=0)

    mlflow_tracking_uri: str = "sqlite:///artifacts/mlflow.db"

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_url: str = "http://127.0.0.1:8000"
    # Optional. When set, every /v1 request must send it in the X-API-Key header.
    api_key: SecretStr = SecretStr("")

    @model_validator(mode="after")
    def _api_key_when_required(self) -> Settings:
        if self.llm_provider == "openai_compatible" and not self.llm_api_key.get_secret_value():
            raise ValueError("LLM_API_KEY must be set when LLM_PROVIDER=openai_compatible")
        return self

    @property
    def resolved_mlflow_uri(self) -> str:
        """MLflow URI with a relative SQLite path made absolute against the project root.

        MLflow resolves ``sqlite:///relative.db`` against the current working directory,
        so running a script from another folder would silently create a second, empty
        database. Anchoring it to the root prevents that.
        """
        prefix = "sqlite:///"
        uri = self.mlflow_tracking_uri
        if uri.startswith(prefix):
            db_path = Path(uri[len(prefix) :])
            if not db_path.is_absolute():
                return prefix + (PROJECT_ROOT / db_path).resolve().as_posix()
        return uri


# --------------------------------------------------------------------------------------
# Cached accessors
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Project config, loaded once per process."""
    return load_config()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Environment settings, loaded once per process."""
    try:
        return Settings()
    except ValidationError as exc:
        raise ConfigError(f"Invalid environment settings (.env):\n{exc}") from exc
