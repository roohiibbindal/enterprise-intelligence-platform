"""Tests for eip.config: YAML validation, path resolution, env settings."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from eip.config import CONFIG_DIR, PROJECT_ROOT, Settings, load_config
from eip.exceptions import ConfigError


def _write_config(tmp_path: Path, mutate) -> Path:
    raw = yaml.safe_load((CONFIG_DIR / "config.yaml").read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_project_root_contains_pyproject():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_default_config_loads_with_absolute_paths():
    cfg = load_config()
    for name, path in cfg.paths.model_dump().items():
        assert path.is_absolute(), name
        assert path.is_relative_to(PROJECT_ROOT), name


def test_splits_are_in_time_order():
    s = load_config().data.splits
    assert s.train.end < s.validation.start
    assert s.validation.end < s.test.start
    assert s.test.end < s.prod_stream.start


def test_overlapping_splits_are_rejected(tmp_path):
    def overlap(raw):
        raw["data"]["splits"]["validation"]["start"] = "2026-02-15"  # inside train

    with pytest.raises(ConfigError, match="overlaps"):
        load_config(_write_config(tmp_path, overlap))


def test_reversed_date_range_is_rejected(tmp_path):
    def reverse(raw):
        raw["data"]["splits"]["test"] = {"start": "2026-06-30", "end": "2026-05-01"}

    with pytest.raises(ConfigError, match="after end"):
        load_config(_write_config(tmp_path, reverse))


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("paths: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(bad)


def test_settings_defaults_without_env_file():
    s = Settings(_env_file=None)
    assert s.llm_provider == "ollama"
    assert s.api_port == 8000


def test_settings_read_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("API_PORT", "9001")
    s = Settings(_env_file=None)
    assert s.llm_provider == "none"
    assert s.api_port == 9001


def test_unknown_provider_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gpt")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_openai_compatible_requires_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        Settings(_env_file=None)


def test_api_key_never_appears_in_repr(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret-123")
    s = Settings(_env_file=None)
    assert "sk-test-secret-123" not in repr(s)
    assert s.llm_api_key.get_secret_value() == "sk-test-secret-123"


def test_relative_mlflow_uri_is_anchored_to_project_root():
    s = Settings(_env_file=None)
    uri = s.resolved_mlflow_uri
    assert uri.startswith("sqlite:///")
    assert Path(uri.removeprefix("sqlite:///")).is_relative_to(PROJECT_ROOT)


def test_env_file_is_read(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LLM_MODEL=qwen3.5:4b\nLOG_LEVEL=DEBUG\n", encoding="utf-8")
    s = Settings(_env_file=env)
    assert s.llm_model == "qwen3.5:4b"
    assert s.log_level == "DEBUG"
