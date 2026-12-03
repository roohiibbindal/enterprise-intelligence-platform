"""Download the CFPB narrative archive exports listed in ``configs/config.yaml``."""

from __future__ import annotations

import logging
import time
import zipfile
from pathlib import Path

import httpx
from tqdm import tqdm

from eip.config import AppConfig
from eip.exceptions import DataDownloadError

logger = logging.getLogger(__name__)

_CHUNK_BYTES = 1024 * 1024


def is_valid_zip(path: Path) -> bool:
    """True if ``path`` exists and has a readable ZIP directory (catches truncated files)."""
    return path.is_file() and zipfile.is_zipfile(path)


def download_file(
    url: str,
    dest: Path,
    timeout: float,
    retries: int = 3,
    client: httpx.Client | None = None,
    backoff_seconds: float = 2.0,
    pdf: bool = False,
) -> Path:
    """Stream ``url`` to ``dest`` with retries.

    The download goes to ``<dest>.part`` first and is renamed only after the size and ZIP
    checks pass, so an interrupted run never leaves a half-written file under the real
    name. ``client`` lets tests inject a mock transport instead of using the network.
    ``pdf=True`` checks for a PDF signature instead of a ZIP directory.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    client = client or httpx.Client(timeout=timeout, follow_redirects=True)
    try:
        return _download_with_retries(client, url, dest, retries, backoff_seconds, pdf)
    finally:
        if owns_client:
            client.close()


def _download_with_retries(
    client: httpx.Client, url: str, dest: Path, retries: int, backoff: float, pdf: bool = False
) -> Path:
    tmp = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                expected = int(resp.headers.get("content-length", 0)) or None
                with (
                    tmp.open("wb") as fh,
                    tqdm(total=expected, unit="B", unit_scale=True, desc=dest.name) as bar,
                ):
                    for chunk in resp.iter_bytes(_CHUNK_BYTES):
                        fh.write(chunk)
                        bar.update(len(chunk))

            size = tmp.stat().st_size
            if expected is not None and size != expected:
                raise DataDownloadError(f"incomplete download: {size} of {expected} bytes")
            if pdf and not tmp.read_bytes()[:5] == b"%PDF-":
                raise DataDownloadError("downloaded file is not a PDF")
            if not pdf and not zipfile.is_zipfile(tmp):
                raise DataDownloadError("downloaded file is not a valid ZIP")
            tmp.replace(dest)
            logger.info("Downloaded %s (%.1f MB)", dest.name, size / 1024**2)
            return dest
        except (httpx.HTTPError, DataDownloadError, OSError) as exc:
            last_error = exc
            logger.warning("Attempt %d/%d for %s failed: %s", attempt, retries, dest.name, exc)
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(backoff**attempt)

    raise DataDownloadError(f"Could not download {url}: {last_error}")


def download_archives(cfg: AppConfig, force: bool = False) -> list[Path]:
    """Download every configured export into ``data/raw``; skip files already valid."""
    raw_dir = cfg.paths.raw_dir
    base = cfg.data.archive_base_url.rstrip("/") + "/"
    paths: list[Path] = []
    for name in cfg.data.archive_files:
        dest = raw_dir / name
        if is_valid_zip(dest) and not force:
            logger.info("Already present, skipping: %s", name)
        else:
            download_file(base + name, dest, timeout=cfg.data.download_timeout_seconds)
        paths.append(dest)
    return paths
