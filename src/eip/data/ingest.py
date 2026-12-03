"""Read raw CFPB exports in chunks and keep only rows that have a narrative.

A two-month export unzips to almost 500 MB of CSV, and most of its rows have no
narrative. Reading it in chunks and filtering each chunk keeps peak memory low on an
8 GB laptop. The result for each export is one Parquet file in ``data/interim``.
"""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

import pandas as pd

from eip.config import AppConfig
from eip.data.schema import (
    INTERIM_COLUMNS,
    RAW_COLUMNS,
    RAW_NARRATIVE_COLUMN,
    RAW_TO_SNAKE,
    validate_raw_columns,
)
from eip.exceptions import DataValidationError

logger = logging.getLogger(__name__)

STATS_FILE = "ingest_stats.json"


def _csv_member(zf: zipfile.ZipFile, source: str) -> str:
    members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    if len(members) != 1:
        raise DataValidationError(f"{source}: expected exactly one CSV, found {members}")
    return members[0]


def read_narrative_rows(zip_path: Path, chunk_rows: int) -> tuple[pd.DataFrame, dict]:
    """Return the rows with a non-empty narrative, plus row-count statistics.

    Every column is read as text (``dtype=str``, empty cells stay ``""``) so that
    nothing is silently converted; typing happens in the cleaning step.
    """
    source = zip_path.name
    with zipfile.ZipFile(zip_path) as zf:
        member = _csv_member(zf, source)
        with zf.open(member) as fh:
            header = pd.read_csv(fh, nrows=0).columns
        validate_raw_columns(header, source)

        total_rows = 0
        parts: list[pd.DataFrame] = []
        with zf.open(member) as fh:
            reader = pd.read_csv(
                fh,
                dtype=str,
                keep_default_na=False,
                usecols=list(RAW_COLUMNS),
                chunksize=chunk_rows,
                encoding="utf-8",
                encoding_errors="replace",
            )
            for chunk in reader:
                total_rows += len(chunk)
                has_text = chunk[RAW_NARRATIVE_COLUMN].str.strip() != ""
                parts.append(chunk.loc[has_text])

    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RAW_COLUMNS)
    frame = frame.rename(columns=RAW_TO_SNAKE)[list(INTERIM_COLUMNS)]
    stats = {
        "file": source,
        "rows_total": total_rows,
        "rows_with_narrative": len(frame),
        "date_min": frame["date_received"].min() if len(frame) else None,
        "date_max": frame["date_received"].max() if len(frame) else None,
    }
    return frame, stats


def interim_path(cfg: AppConfig, archive_name: str) -> Path:
    return cfg.paths.interim_dir / (Path(archive_name).stem + ".parquet")


def ingest_archives(cfg: AppConfig, force: bool = False) -> list[dict]:
    """Convert every configured raw export to an interim Parquet file.

    Files already converted are skipped unless ``force`` is set; their statistics are
    read back from ``ingest_stats.json`` so the data report stays complete.
    """
    interim_dir = cfg.paths.interim_dir
    interim_dir.mkdir(parents=True, exist_ok=True)
    stats_path = interim_dir / STATS_FILE
    saved: dict[str, dict] = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    )

    all_stats: list[dict] = []
    for name in cfg.data.archive_files:
        raw = cfg.paths.raw_dir / name
        out = interim_path(cfg, name)
        if out.is_file() and name in saved and not force:
            logger.info("Interim file exists, skipping: %s", out.name)
            all_stats.append(saved[name])
            continue
        if not raw.is_file():
            raise DataValidationError(
                f"Raw file not found: {raw}. Run: python scripts\\download_data.py"
            )
        logger.info("Ingesting %s ...", name)
        frame, stats = read_narrative_rows(raw, cfg.data.csv_chunk_rows)
        frame.to_parquet(out, index=False)
        logger.info(
            "  %s: %d of %d rows have a narrative (%s to %s)",
            name,
            stats["rows_with_narrative"],
            stats["rows_total"],
            stats["date_min"],
            stats["date_max"],
        )
        saved[name] = stats
        all_stats.append(stats)

    stats_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return all_stats


def load_interim(cfg: AppConfig, columns: list[str] | None = None) -> pd.DataFrame:
    """Load all interim files (optionally a subset of columns) into one frame."""
    frames = []
    for name in cfg.data.archive_files:
        path = interim_path(cfg, name)
        if not path.is_file():
            raise DataValidationError(
                f"Interim file missing: {path}. Run: python scripts\\build_dataset.py"
            )
        frames.append(pd.read_parquet(path, columns=columns))
    return pd.concat(frames, ignore_index=True)
