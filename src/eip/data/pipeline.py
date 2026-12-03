"""End-to-end dataset build: interim files -> cleaned, deduplicated, split Parquet files.

Run through ``scripts/build_dataset.py``. Output:

* ``data/processed/{train,validation,test,prod_stream}.parquet``
* ``reports/data/data_report.json`` and ``data_report.md`` (every number measured)
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from eip.config import AppConfig
from eip.data.clean import check_processed_frame, clean_frame, deduplicate
from eip.data.ingest import ingest_archives, interim_path
from eip.data.schema import SPLIT_NAMES
from eip.data.split import assign_splits, cap_rows_by_month, check_leakage

logger = logging.getLogger(__name__)


def processed_path(cfg: AppConfig, split: str) -> Path:
    return cfg.paths.processed_dir / f"{split}.parquet"


def load_split(cfg: AppConfig, split: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Load one processed split. Used by every later milestone."""
    return pd.read_parquet(processed_path(cfg, split), columns=columns)


def _split_summary(frame: pd.DataFrame) -> dict:
    target = frame["target_relief"]
    labelled = int(target.notna().sum())
    return {
        "rows": len(frame),
        "date_min": str(frame["date_received"].min().date()) if len(frame) else None,
        "date_max": str(frame["date_received"].max().date()) if len(frame) else None,
        "rows_with_target": labelled,
        "relief_rate": round(float(target.dropna().mean()), 4) if labelled else None,
        "products": int(frame["product"].nunique()),
        "companies": int(frame["company"].nunique()),
        "median_words": int(frame["word_count"].median()) if len(frame) else None,
    }


def build_dataset(cfg: AppConfig, force_ingest: bool = False) -> dict:
    """Run ingest, cleaning, deduplication, splitting and the leakage check."""
    started = datetime.now(UTC)
    ingest_stats = ingest_archives(cfg, force=force_ingest)

    # Clean one export at a time so only cleaned (smaller) frames are held together.
    drops: Counter = Counter()
    cleaned_parts = []
    for name in cfg.data.archive_files:
        raw_frame = pd.read_parquet(interim_path(cfg, name))
        cleaned, dropped = clean_frame(raw_frame, cfg.data)
        drops.update(dropped)
        cleaned_parts.append(cleaned)
        logger.info("Cleaned %s: %d -> %d rows", name, len(raw_frame), len(cleaned))
        del raw_frame
    df = pd.concat(cleaned_parts, ignore_index=True)
    rows_after_cleaning = len(df)
    del cleaned_parts

    df, dedup_drops = deduplicate(df)
    drops.update(dedup_drops)
    rows_after_dedup = len(df)

    df, outside = assign_splits(df, cfg.data.splits)
    drops["outside_split_windows"] += outside
    check_processed_frame(df)

    splits = {name: df.loc[df["split"] == name].reset_index(drop=True) for name in SPLIT_NAMES}
    train_rows_before_cap = len(splits["train"])
    splits["train"] = cap_rows_by_month(
        splits["train"], cfg.data.max_train_rows, cfg.data.random_seed
    )
    overlaps = check_leakage(splits)

    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_parquet(processed_path(cfg, name), index=False)
        logger.info("Wrote %s: %d rows", processed_path(cfg, name).name, len(frame))

    report = {
        "built_at_utc": started.isoformat(timespec="seconds"),
        "config": {
            "exclude_products": cfg.data.exclude_products,
            "min_informative_words": cfg.data.min_informative_words,
            "max_train_rows": cfg.data.max_train_rows,
            "random_seed": cfg.data.random_seed,
        },
        "ingest": ingest_stats,
        "funnel": {
            "raw_rows": sum(s["rows_total"] for s in ingest_stats),
            "rows_with_narrative": sum(s["rows_with_narrative"] for s in ingest_stats),
            "after_cleaning": rows_after_cleaning,
            "after_dedup": rows_after_dedup,
            "train_rows_before_cap": train_rows_before_cap,
        },
        "dropped": dict(drops),
        "splits": {name: _split_summary(frame) for name, frame in splits.items()},
        "leakage_check": {"passed": True, "overlaps": overlaps},
    }
    write_report(report, cfg.paths.reports_dir / "data")
    return report


def write_report(report: dict, out_dir: Path) -> Path:
    """Write the data report as JSON (for code) and Markdown (for people)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    f, d = report["funnel"], report["dropped"]
    lines = [
        "# Data report",
        "",
        f"Built {report['built_at_utc']} UTC. Every number below is measured by "
        "`scripts/build_dataset.py`.",
        "",
        "## Funnel",
        "",
        "| Step | Rows |",
        "| --- | ---: |",
        f"| Raw complaints in the exports | {f['raw_rows']:,} |",
        f"| With a narrative | {f['rows_with_narrative']:,} |",
        f"| After scope filter and cleaning | {f['after_cleaning']:,} |",
        f"| After deduplication | {f['after_dedup']:,} |",
        "",
        "## Rows removed, by reason",
        "",
        "| Reason | Rows |",
        "| --- | ---: |",
        *[f"| {reason} | {count:,} |" for reason, count in sorted(d.items())],
        "",
        "## Splits",
        "",
        "| Split | Rows | Dates | Rows with target | Relief rate | Median words |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for name, s in report["splits"].items():
        rate = f"{s['relief_rate']:.1%}" if s["relief_rate"] is not None else "-"
        lines.append(
            f"| {name} | {s['rows']:,} | {s['date_min']} to {s['date_max']} | "
            f"{s['rows_with_target']:,} | {rate} | {s['median_words']} |"
        )
    lines += [
        "",
        f"Training rows before the {report['config']['max_train_rows']:,}-row cap: "
        f"{f['train_rows_before_cap']:,} (sampled in proportion to each month, seed "
        f"{report['config']['random_seed']}).",
        "",
        "## Leakage check",
        "",
        "Passed: no complaint ID or narrative appears in two splits, every split ends "
        "before the next begins, and no post-outcome column is present.",
        "",
    ]
    md_path = out_dir / "data_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path
