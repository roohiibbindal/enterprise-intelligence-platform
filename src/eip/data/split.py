"""Time-based split, training-row cap and the leakage check."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from eip.config import SplitsConfig
from eip.data.schema import FORBIDDEN_COLUMNS, SPLIT_NAMES
from eip.exceptions import DataValidationError

logger = logging.getLogger(__name__)


def assign_splits(df: pd.DataFrame, splits: SplitsConfig) -> tuple[pd.DataFrame, int]:
    """Label each row by the date window it falls in; drop rows outside every window.

    Returns the labelled frame and the number of rows dropped for being out of range.
    Windows are inclusive and validated as non-overlapping by ``SplitsConfig``.
    """
    df = df.copy()
    labels = pd.Series(pd.NA, index=df.index, dtype="string")
    dates = df["date_received"].dt.normalize()
    for name in SPLIT_NAMES:
        window = getattr(splits, name)
        in_window = dates.between(pd.Timestamp(window.start), pd.Timestamp(window.end))
        labels[in_window] = name
    df["split"] = labels
    outside = df["split"].isna()
    return df.loc[~outside].reset_index(drop=True), int(outside.sum())


def cap_rows_by_month(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """Down-sample to about ``max_rows`` rows, keeping each month's share unchanged.

    Used on the training split only (8 GB RAM budget). Sampling the same fraction from
    every month keeps the time profile of the training data intact.
    """
    if len(df) <= max_rows:
        return df
    # Largest-remainder quotas: each month gets its proportional share, rounded so the
    # total is exactly max_rows (plain per-month rounding can overshoot the cap).
    counts = df["month"].value_counts().sort_index()
    exact = counts * max_rows / len(df)
    quota = np.floor(exact).astype(int)
    leftover = max_rows - int(quota.sum())
    if leftover:
        top_up = (exact - quota).sort_values(ascending=False, kind="stable").index[:leftover]
        quota[top_up] += 1
    sampled = pd.concat(
        group.sample(n=int(quota[month]), random_state=seed) for month, group in df.groupby("month")
    )
    return sampled.sort_values(["date_received", "complaint_id"]).reset_index(drop=True)


def check_leakage(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Fail the build if any split could leak information into another.

    Checks: no forbidden column present, no complaint ID or narrative in two splits,
    and every split strictly earlier than the next one. Returns overlap counts (all
    zero when the check passes) for the data report.
    """
    for name, frame in splits.items():
        leaked = FORBIDDEN_COLUMNS & set(frame.columns)
        if leaked:
            raise DataValidationError(f"Split '{name}' contains forbidden columns: {leaked}")

    overlaps: dict[str, int] = {}
    names = [n for n in SPLIT_NAMES if n in splits]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ids = len(set(splits[a]["complaint_id"]) & set(splits[b]["complaint_id"]))
            texts = len(set(splits[a]["narrative_hash"]) & set(splits[b]["narrative_hash"]))
            overlaps[f"{a}~{b}"] = ids + texts
            if ids or texts:
                raise DataValidationError(
                    f"Leakage between '{a}' and '{b}': {ids} shared IDs, {texts} shared narratives"
                )
            both_filled = len(splits[a]) > 0 and len(splits[b]) > 0
            if both_filled and splits[a]["date_received"].max() >= splits[b]["date_received"].min():
                raise DataValidationError(f"'{a}' is not strictly earlier than '{b}'")
    return overlaps
