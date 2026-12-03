"""Cleaning, typing, target creation and deduplication.

Every rule here was chosen from what the raw exports actually contain (measured in
Milestone 3). Each step reports how many rows it removed, so the data report can show
the full funnel from raw rows to modelling rows.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter

import pandas as pd

from eip.config import DataConfig
from eip.data.schema import PROCESSED_COLUMNS, SPLIT_NAMES
from eip.exceptions import DataValidationError

logger = logging.getLogger(__name__)

# Target definition (task A): did the complaint end with relief for the consumer?
RELIEF_POSITIVE = frozenset({"Closed with monetary relief", "Closed with non-monetary relief"})
RELIEF_NEGATIVE = frozenset({"Closed with explanation"})
# "Untimely response" and "In progress" are not resolved outcomes -> target is missing.

CATEGORICAL_COLUMNS = ("product", "sub_product", "issue", "sub_issue", "company", "state")

# Some narratives were stored as a Python bytes literal, e.g. b'text...' (about 1,200 rows).
# About a fifth of them were cut off before the closing quote, so prefix and suffix are
# handled separately.
_BYTES_PREFIX = re.compile(r"""^b(['"])""")
_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[A-Za-z]{2,}")
# Redaction tokens: the CFPB replaces names, dates and account numbers with runs of X.
_REDACTION = re.compile(r"X{2,}")
_US_STATE = re.compile(r"^[A-Z]{2}$")


def clean_narrative(text: str) -> str:
    """Normalize one narrative without changing its meaning.

    Unwraps bytes-literal artifacts, turns literal ``\\n`` / ``\\t`` sequences into spaces
    and collapses all whitespace. Case, punctuation and ``XXXX`` redactions are kept:
    later steps (TF-IDF, embeddings, NER) decide how to treat them.
    """
    t = text.strip()
    match = _BYTES_PREFIX.match(t)
    if match:
        quote = match.group(1)
        t = t[2:]
        if t.endswith(quote):
            t = t[:-1]
    t = t.replace("\\n", " ").replace("\\t", " ").replace("\\r", " ")
    return _WHITESPACE.sub(" ", t).strip()


def narrative_hash(text: str) -> str:
    """Stable fingerprint for duplicate detection: case- and whitespace-insensitive."""
    key = _WHITESPACE.sub(" ", text.lower()).strip()
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def informative_word_count(text: str) -> int:
    """Count words of 2+ letters that are not redaction tokens such as ``XXXX``."""
    return sum(1 for w in _WORD.findall(text) if not _REDACTION.fullmatch(w))


def count_redactions(text: str) -> int:
    """Number of redaction runs (XXXX, XX/XX/XXXX counts each run of X)."""
    return len(_REDACTION.findall(text))


def map_relief_target(responses: pd.Series) -> pd.Series:
    """1 = relief, 0 = closed with explanation, <NA> = unresolved or unknown outcome."""
    target = pd.Series(pd.NA, index=responses.index, dtype="Int8")
    target[responses.isin(RELIEF_POSITIVE)] = 1
    target[responses.isin(RELIEF_NEGATIVE)] = 0
    return target


def clean_frame(df: pd.DataFrame, cfg: DataConfig) -> tuple[pd.DataFrame, Counter]:
    """Clean one interim frame. Returns the cleaned frame and per-reason drop counts.

    Steps, in order: product scope filter, text cleanup, minimum-content filter, typing,
    derived fields, target. Forbidden (leaky) columns are dropped here by selecting
    ``PROCESSED_COLUMNS`` only.
    """
    dropped: Counter = Counter()
    df = df.copy()

    for col in (*CATEGORICAL_COLUMNS, "narrative", "tags", "company_response"):
        df[col] = df[col].astype("string").str.strip()

    # 1. Scope: drop excluded products (see configs/config.yaml for the reason).
    excluded = df["product"].isin(cfg.exclude_products)
    dropped["excluded_product"] += int(excluded.sum())
    df = df.loc[~excluded]

    # 2. Text cleanup and minimum content.
    df["narrative"] = df["narrative"].map(clean_narrative).astype("string")
    informative = df["narrative"].map(informative_word_count)
    too_short = informative < cfg.min_informative_words
    dropped["too_few_informative_words"] += int(too_short.sum())
    df = df.loc[~too_short]

    # 3. Types. Bad dates or IDs are dropped and counted rather than guessed.
    df["date_received"] = pd.to_datetime(df["date_received"], format="%Y-%m-%d", errors="coerce")
    df["complaint_id"] = pd.to_numeric(df["complaint_id"], errors="coerce")
    invalid = df["date_received"].isna() | df["complaint_id"].isna()
    dropped["invalid_date_or_id"] += int(invalid.sum())
    df = df.loc[~invalid]
    df["complaint_id"] = df["complaint_id"].astype("int64")

    # 4. Categoricals: empty -> missing; state must be a 2-letter code.
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].replace("", pd.NA)
    df.loc[~df["state"].fillna("").str.match(_US_STATE), "state"] = pd.NA

    # 5. Derived fields.
    tags = df["tags"].fillna("")
    df["tag_older_american"] = tags.str.contains("Older American", regex=False)
    df["tag_servicemember"] = tags.str.contains("Servicemember", regex=False)
    df["month"] = df["date_received"].dt.strftime("%Y-%m")
    df["word_count"] = df["narrative"].str.split().str.len().astype("int32")
    df["redaction_count"] = df["narrative"].str.count(_REDACTION.pattern).astype("int32")
    df["narrative_hash"] = df["narrative"].map(narrative_hash)
    df["target_relief"] = map_relief_target(df["company_response"])
    df["split"] = pd.NA

    return df[list(PROCESSED_COLUMNS)].reset_index(drop=True), dropped


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, Counter]:
    """Drop repeated complaint IDs and repeated narratives, keeping the earliest.

    Sorting by date first means a narrative that reappears later (a template resubmitted
    in a later month) is removed from the later month. Because this runs on all months
    together before splitting, no narrative can appear in two splits.
    """
    dropped: Counter = Counter()
    df = df.sort_values(["date_received", "complaint_id"], kind="stable")

    dup_id = df["complaint_id"].duplicated(keep="first")
    dropped["duplicate_complaint_id"] += int(dup_id.sum())
    df = df.loc[~dup_id]

    dup_text = df["narrative_hash"].duplicated(keep="first")
    dropped["duplicate_narrative"] += int(dup_text.sum())
    return df.loc[~dup_text].reset_index(drop=True), dropped


def check_processed_frame(df: pd.DataFrame) -> None:
    """Schema guard for processed data: exact columns, no nulls where none are allowed."""
    if list(df.columns) != list(PROCESSED_COLUMNS):
        raise DataValidationError(f"Unexpected processed columns: {list(df.columns)}")
    for col in ("complaint_id", "date_received", "product", "narrative", "narrative_hash"):
        if df[col].isna().any():
            raise DataValidationError(f"Column '{col}' has missing values after cleaning")
    bad_splits = set(df["split"].dropna().unique()) - set(SPLIT_NAMES)
    if bad_splits:
        raise DataValidationError(f"Unknown split labels: {bad_splits}")
