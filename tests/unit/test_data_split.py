"""Tests for eip.data.split: windows, training cap, leakage check."""

from __future__ import annotations

import pandas as pd
import pytest

from eip.config import get_config
from eip.data.split import assign_splits, cap_rows_by_month, check_leakage
from eip.exceptions import DataValidationError


def frame(dates: list[str], start_id: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "complaint_id": range(start_id, start_id + len(dates)),
            "date_received": pd.to_datetime(dates),
            "month": [d[:7] for d in dates],
            "narrative_hash": [f"h{start_id + i}" for i in range(len(dates))],
        }
    )


def test_assign_splits_uses_configured_windows():
    splits_cfg = get_config().data.splits
    df = frame(["2025-09-01", "2026-02-28", "2026-03-01", "2026-05-15", "2026-07-29", "2027-01-01"])
    labelled, outside = assign_splits(df, splits_cfg)
    assert outside == 1
    assert labelled["split"].tolist() == ["train", "train", "validation", "test", "prod_stream"]


def test_cap_keeps_month_shares_and_is_reproducible():
    df = frame(["2025-09-10"] * 600 + ["2025-10-10"] * 400)
    a = cap_rows_by_month(df, max_rows=100, seed=42)
    b = cap_rows_by_month(df, max_rows=100, seed=42)
    assert len(a) == 100
    assert a["month"].value_counts().to_dict() == {"2025-09": 60, "2025-10": 40}
    assert a["complaint_id"].tolist() == b["complaint_id"].tolist()


def test_cap_leaves_small_frames_alone():
    df = frame(["2025-09-10"] * 5)
    assert len(cap_rows_by_month(df, max_rows=100, seed=1)) == 5


def test_leakage_check_passes_on_clean_splits():
    splits = {"train": frame(["2025-09-01"]), "validation": frame(["2026-03-01"], start_id=50)}
    assert check_leakage(splits) == {"train~validation": 0}


def test_leakage_check_catches_shared_narrative():
    a, b = frame(["2025-09-01"]), frame(["2026-03-01"], start_id=50)
    b.loc[0, "narrative_hash"] = a.loc[0, "narrative_hash"]
    with pytest.raises(DataValidationError, match="shared narratives"):
        check_leakage({"train": a, "validation": b})


def test_leakage_check_catches_time_overlap():
    a, b = frame(["2026-03-02"]), frame(["2026-03-01"], start_id=50)
    with pytest.raises(DataValidationError, match="strictly earlier"):
        check_leakage({"train": a, "validation": b})


def test_leakage_check_catches_forbidden_column():
    a = frame(["2025-09-01"]).assign(timely_response="Yes")
    with pytest.raises(DataValidationError, match="forbidden"):
        check_leakage({"train": a})
