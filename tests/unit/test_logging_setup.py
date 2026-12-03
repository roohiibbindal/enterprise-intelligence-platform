"""Tests for eip.logging_setup."""

from __future__ import annotations

import logging

import pytest

from eip.logging_setup import setup_logging


def _flush_handlers() -> None:
    for handler in logging.getLogger().handlers:
        handler.flush()


def test_writes_to_per_process_file(tmp_path):
    log_file = setup_logging("unit_test", level="INFO", log_dir=tmp_path, force=True)
    logging.getLogger("eip.test").info("hello from the test")
    _flush_handlers()
    assert log_file == tmp_path / "unit_test.log"
    assert "hello from the test" in log_file.read_text(encoding="utf-8")


def test_level_filters_messages(tmp_path):
    log_file = setup_logging("level_test", level="WARNING", log_dir=tmp_path, force=True)
    logging.getLogger("eip.test").info("should not appear")
    logging.getLogger("eip.test").warning("should appear")
    _flush_handlers()
    text = log_file.read_text(encoding="utf-8")
    assert "should appear" in text
    assert "should not appear" not in text


@pytest.mark.parametrize("bad_name", ["../evil", "a b", "", "api.log"])
def test_rejects_unsafe_app_names(tmp_path, bad_name):
    with pytest.raises(ValueError):
        setup_logging(bad_name, log_dir=tmp_path, force=True)
