"""Logging configuration shared by scripts, the API and the Streamlit app.

Each process writes to its own rotating file (``logs/<app_name>.log``). On Windows a
``RotatingFileHandler`` cannot rename a file that another process still has open, so
sharing one log file between the API and the UI would raise ``PermissionError`` at
rollover. One file per process avoids that.
"""

from __future__ import annotations

import logging
import logging.config
import re
from pathlib import Path

import yaml

from eip.config import CONFIG_DIR, get_config, get_settings

_configured_for: str | None = None
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def setup_logging(
    app_name: str = "eip",
    level: str | None = None,
    log_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """Configure root logging once per process and return the log file path.

    Args:
        app_name: Short process name used for the log file, e.g. ``"api"`` or ``"train_ml"``.
        level: Log level override; defaults to ``LOG_LEVEL`` from ``.env``.
        log_dir: Directory override (used by tests); defaults to ``paths.logs_dir``.
        force: Reconfigure even if logging was already set up in this process.
    """
    global _configured_for
    if not _SAFE_NAME.match(app_name):
        raise ValueError(f"app_name must be letters, digits, '_' or '-': {app_name!r}")

    log_dir = log_dir or get_config().paths.logs_dir
    log_file = log_dir / f"{app_name}.log"
    if _configured_for == str(log_file) and not force:
        return log_file

    log_dir.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load((CONFIG_DIR / "logging.yaml").read_text(encoding="utf-8"))
    spec["handlers"]["file"]["filename"] = str(log_file)
    spec["root"]["level"] = (level or get_settings().log_level).upper()

    logging.config.dictConfig(spec)
    logging.captureWarnings(True)
    _configured_for = str(log_file)
    return log_file
