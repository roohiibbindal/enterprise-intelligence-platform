"""Milestone 2 validation gate: check that this machine can run the project.

Run from the repository root with the virtual environment active:

    python scripts\\check_env.py

Exit code 0 = every required check passed. Exit code 1 = at least one FAIL.
WARN lines are advisory (e.g. low RAM, Ollama not running yet) and do not fail the run.
"""

from __future__ import annotations

import importlib
import logging
import os
import platform
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version

import httpx
import psutil

from eip.config import PROJECT_ROOT, get_config, get_settings
from eip.exceptions import ConfigError
from eip.logging_setup import setup_logging

logger = logging.getLogger("check_env")

# MLflow prints an AI-assistant hint on import (imported later, in check_packages);
# it is noise in this report.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# (import name, distribution name) for every library the project depends on.
REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("lightgbm", "lightgbm"),
    ("shap", "shap"),
    ("matplotlib", "matplotlib"),
    ("torch", "torch"),
    ("sentence_transformers", "sentence-transformers"),
    ("spacy", "spacy"),
    ("chromadb", "chromadb"),
    ("pypdf", "pypdf"),
    ("docx", "python-docx"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("streamlit", "streamlit"),
    ("mlflow", "mlflow"),
    ("pydantic", "pydantic"),
    ("pydantic_settings", "pydantic-settings"),
]

MIN_RAM_GB = 8
MIN_FREE_DISK_GB = 15


class Report:
    """Collects PASS / WARN / FAIL results and logs them as they happen."""

    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def ok(self, msg: str) -> None:
        logger.info("PASS  %s", msg)

    def warn(self, msg: str) -> None:
        self.warnings += 1
        logger.warning("WARN  %s", msg)

    def fail(self, msg: str) -> None:
        self.failures += 1
        logger.error("FAIL  %s", msg)


def check_python(r: Report) -> None:
    v = sys.version_info
    if (v.major, v.minor) == (3, 12):
        r.ok(f"Python {platform.python_version()} ({sys.executable})")
    else:
        r.fail(f"Python {platform.python_version()} found; this project is pinned to 3.12")
    if sys.prefix == sys.base_prefix:
        r.warn("Not running inside a virtual environment (.venv not activated?)")
    else:
        r.ok(f"Virtual environment active: {sys.prefix}")


def check_hardware(r: Report) -> None:
    ram_gb = psutil.virtual_memory().total / 1024**3
    msg = f"RAM {ram_gb:.1f} GB, {psutil.cpu_count(logical=True)} logical CPUs"
    # Windows reports a little under the nominal size (e.g. 7.8 GB on an 8 GB laptop).
    (r.ok if ram_gb >= MIN_RAM_GB - 0.5 else r.warn)(msg)

    free_gb = shutil.disk_usage(PROJECT_ROOT).free / 1024**3
    msg = f"Free disk on project drive: {free_gb:.1f} GB"
    (r.ok if free_gb >= MIN_FREE_DISK_GB else r.warn)(msg + f" (recommend >= {MIN_FREE_DISK_GB})")


def check_packages(r: Report) -> None:
    for import_name, dist_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
            r.ok(f"{dist_name}=={version(dist_name)}")
        except (ImportError, PackageNotFoundError, OSError) as exc:
            # OSError covers Windows DLL load failures (e.g. missing VC++ runtime for torch).
            r.fail(f"{dist_name}: {type(exc).__name__}: {exc}")


def check_torch(r: Report) -> None:
    try:
        import torch

        x = torch.ones(2, 2) @ torch.ones(2, 2)
        assert float(x.sum()) == 8.0
        r.ok(
            f"torch CPU tensor math works ({torch.get_num_threads()} threads, "
            f"CUDA available: {torch.cuda.is_available()})"
        )
    except Exception as exc:  # noqa: BLE001 - report any failure, keep checking
        r.fail(f"torch smoke test: {exc}")


def check_spacy_model(r: Report) -> None:
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
        ents = [(e.text, e.label_) for e in nlp("I was charged $250 by Example Bank.").ents]
        r.ok(f"spaCy model en_core_web_sm loads; sample entities: {ents}")
    except Exception as exc:  # noqa: BLE001
        r.fail(f"spaCy model en_core_web_sm: {exc}")


def check_config(r: Report) -> None:
    try:
        cfg = get_config()
        r.ok(
            f"configs/config.yaml valid ({len(cfg.data.archive_files)} archive files, "
            f"train {cfg.data.splits.train.start} to {cfg.data.splits.train.end})"
        )
        for name, path in cfg.paths.model_dump().items():
            if path.is_dir():
                r.ok(f"{name}: {path}")
            else:
                r.fail(f"{name} missing: {path}")
    except ConfigError as exc:
        r.fail(str(exc))

    env_file = PROJECT_ROOT / ".env"
    if env_file.is_file():
        r.ok(".env found")
    else:
        r.warn(".env not found; defaults are used (run: copy .env.example .env)")
    try:
        s = get_settings()
        r.ok(f"Settings valid: LLM_PROVIDER={s.llm_provider}, LLM_MODEL={s.llm_model}")
        r.ok(f"MLflow tracking URI: {s.resolved_mlflow_uri}")
    except ConfigError as exc:
        r.fail(str(exc))


def check_ollama(r: Report) -> None:
    """Advisory only: Ollama is needed from Milestone 8 onward."""
    s = get_settings()
    if s.llm_provider != "ollama":
        r.ok(f"LLM provider is '{s.llm_provider}'; Ollama check skipped")
        return
    try:
        resp = httpx.get(f"{s.llm_base_url.rstrip('/')}/api/tags", timeout=3)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        if s.llm_model in models:
            r.ok(f"Ollama reachable; model {s.llm_model} is pulled")
        else:
            r.warn(f"Ollama reachable but {s.llm_model} not pulled (needed from Milestone 8)")
    except (httpx.HTTPError, ValueError) as exc:
        r.warn(
            f"Ollama not reachable at {s.llm_base_url} (needed from Milestone 8): "
            f"{type(exc).__name__}"
        )


def main() -> int:
    setup_logging("check_env")
    logger.info("Project root: %s", PROJECT_ROOT)
    r = Report()
    for check in (
        check_python,
        check_hardware,
        check_config,
        check_packages,
        check_torch,
        check_spacy_model,
        check_ollama,
    ):
        check(r)
    logger.info("Summary: %d failure(s), %d warning(s)", r.failures, r.warnings)
    if r.failures:
        logger.error("Environment NOT ready. Fix the FAIL lines above and re-run.")
        return 1
    logger.info("Environment ready for Milestone 3.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
