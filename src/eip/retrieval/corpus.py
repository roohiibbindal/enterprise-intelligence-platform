"""Starter corpus: public CFPB examination procedures, downloaded and hash-checked."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from eip.config import AppConfig
from eip.data.download import download_file

logger = logging.getLogger(__name__)


def starter_dir(cfg: AppConfig) -> Path:
    return cfg.paths.documents_dir / "starter"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_starter_corpus(cfg: AppConfig, force: bool = False) -> list[Path]:
    """Download each starter PDF unless a copy with the expected hash is already present.

    A hash mismatch means the CFPB has replaced the file since this project was built; the
    new version is kept and a warning is logged, because the retrieval evaluation set was
    written against the recorded versions.
    """
    folder = starter_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in cfg.rag.starter_corpus:
        path = folder / item.file
        if path.is_file() and not force and sha256_of(path) == item.sha256:
            logger.info("Present and verified: %s", item.file)
        else:
            download_file(cfg.rag.starter_base_url + item.file, path, timeout=120, pdf=True)
            if sha256_of(path) != item.sha256:
                logger.warning(
                    "%s differs from the recorded version (the CFPB may have updated "
                    "it); evaluation page numbers may not match.",
                    item.file,
                )
        paths.append(path)
    return paths
