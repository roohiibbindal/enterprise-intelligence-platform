"""End-to-end build on fixture exports: ingest -> clean -> dedupe -> split -> report."""

from __future__ import annotations

import json

import pandas as pd

from eip.config import get_config
from eip.data.pipeline import build_dataset, load_split
from eip.data.schema import FORBIDDEN_COLUMNS, PROCESSED_COLUMNS
from tests.conftest import raw_row, write_raw_zip


def test_build_dataset_end_to_end(tmp_path):
    base = get_config()
    paths = base.paths.model_copy(
        update={
            name: tmp_path / name
            for name in ("raw_dir", "interim_dir", "processed_dir", "reports_dir")
        }
    )
    data = base.data.model_copy(update={"archive_files": ["a.zip", "b.zip"], "max_train_rows": 2})
    cfg = base.model_copy(update={"paths": paths, "data": data})
    paths.raw_dir.mkdir()

    template = "Template complaint text that a credit repair company submitted many times."
    write_raw_zip(
        paths.raw_dir / "a.zip",
        [
            raw_row(**{"Complaint ID": "1", "Date received": "2025-09-03"}),
            raw_row(
                **{
                    "Complaint ID": "2",
                    "Date received": "2025-10-03",
                    "Consumer complaint narrative": template,
                }
            ),
            raw_row(
                **{
                    "Complaint ID": "3",
                    "Date received": "2025-11-03",
                    "Consumer complaint narrative": "Another distinct complaint about fees "
                    "charged twice on my checking account.",
                }
            ),
            raw_row(
                **{
                    "Complaint ID": "4",
                    "Date received": "2025-12-03",
                    "Product": data.exclude_products[0],
                }
            ),
        ],
    )
    write_raw_zip(
        paths.raw_dir / "b.zip",
        [
            raw_row(
                **{
                    "Complaint ID": "5",
                    "Date received": "2026-03-10",
                    "Consumer complaint narrative": template,
                }
            ),  # duplicate of 2
            raw_row(
                **{
                    "Complaint ID": "6",
                    "Date received": "2026-05-10",
                    "Consumer complaint narrative": "My loan servicer lost my payment and "
                    "charged late fees.",
                    "Company response to consumer": "Closed with monetary relief",
                }
            ),
            raw_row(
                **{
                    "Complaint ID": "7",
                    "Date received": "2026-07-10",
                    "Consumer complaint narrative": "The money transfer never arrived and "
                    "support stopped replying.",
                }
            ),
        ],
    )

    report = build_dataset(cfg)

    assert report["funnel"]["raw_rows"] == 7
    assert report["dropped"]["excluded_product"] == 1
    assert report["dropped"]["duplicate_narrative"] == 1
    assert report["funnel"]["train_rows_before_cap"] == 3
    assert report["splits"]["train"]["rows"] == 2  # capped
    assert report["splits"]["validation"]["rows"] == 0  # its only row was a duplicate
    assert report["splits"]["test"]["relief_rate"] == 1.0
    assert report["leakage_check"]["passed"]

    for split in ("train", "validation", "test", "prod_stream"):
        frame = load_split(cfg, split)
        assert list(frame.columns) == list(PROCESSED_COLUMNS)
        assert not FORBIDDEN_COLUMNS & set(frame.columns)
    assert load_split(cfg, "prod_stream")["complaint_id"].tolist() == [7]

    saved = json.loads((paths.reports_dir / "data" / "data_report.json").read_text("utf-8"))
    assert saved["funnel"] == report["funnel"]
    assert (paths.reports_dir / "data" / "data_report.md").is_file()

    # Second run reuses the interim files and gives the same result.
    again = build_dataset(cfg)
    assert again["splits"] == report["splits"]
    assert isinstance(load_split(cfg, "train"), pd.DataFrame)
