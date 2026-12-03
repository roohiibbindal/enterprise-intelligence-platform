"""Tests for eip.data.clean: text cleanup, target mapping, cleaning rules, dedupe."""

from __future__ import annotations

import pandas as pd
import pytest

from eip.config import get_config
from eip.data.clean import (
    clean_frame,
    clean_narrative,
    deduplicate,
    informative_word_count,
    map_relief_target,
    narrative_hash,
)
from eip.data.schema import FORBIDDEN_COLUMNS, INTERIM_COLUMNS, PROCESSED_COLUMNS, RAW_TO_SNAKE
from tests.conftest import raw_row


def interim_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).rename(columns=RAW_TO_SNAKE)[list(INTERIM_COLUMNS)]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("b'Closed quote wrapper'", "Closed quote wrapper"),
        ('b"Double quote wrapper"', "Double quote wrapper"),
        ("b'Truncated wrapper with no closing quote", "Truncated wrapper with no closing quote"),
        ("Line one\\nLine two", "Line one Line two"),
        ("  lots   of\n\nspace\t here ", "lots of space here"),
        ("bank fees were charged", "bank fees were charged"),  # a leading 'b' word is kept
    ],
)
def test_clean_narrative(raw, expected):
    assert clean_narrative(raw) == expected


def test_hash_ignores_case_and_whitespace():
    assert narrative_hash("Hello  World") == narrative_hash("hello world")
    assert narrative_hash("hello world") != narrative_hash("hello there")


def test_informative_words_skip_redactions():
    assert informative_word_count("XXXX XXXX XX/XX/XXXX") == 0
    assert informative_word_count("My XXXX account was closed") == 4


def test_relief_target_mapping():
    responses = pd.Series(
        [
            "Closed with monetary relief",
            "Closed with non-monetary relief",
            "Closed with explanation",
            "Untimely response",
            "In progress",
        ]
    )
    assert map_relief_target(responses).tolist() == [1, 1, 0, pd.NA, pd.NA]


def test_clean_frame_rules():
    cfg = get_config().data
    rows = [
        raw_row(**{"Complaint ID": "1"}),
        raw_row(**{"Complaint ID": "2", "Product": cfg.exclude_products[0]}),
        raw_row(**{"Complaint ID": "3", "Consumer complaint narrative": "XXXX XXXX ok"}),
        raw_row(**{"Complaint ID": "4", "Date received": "not-a-date"}),
        raw_row(**{"Complaint ID": "5", "State": "UNITED STATES MINOR OUTLYING ISLANDS"}),
        raw_row(**{"Complaint ID": "6", "Tags": "Older American, Servicemember"}),
        raw_row(
            **{
                "Complaint ID": "7",
                "Company response to consumer": "Closed with monetary relief",
            }
        ),
    ]
    cleaned, dropped = clean_frame(interim_frame(rows), cfg)

    assert dropped["excluded_product"] == 1
    assert dropped["too_few_informative_words"] == 1
    assert dropped["invalid_date_or_id"] == 1
    assert sorted(cleaned["complaint_id"]) == [1, 5, 6, 7]
    assert list(cleaned.columns) == list(PROCESSED_COLUMNS)
    assert not FORBIDDEN_COLUMNS & set(cleaned.columns)

    by_id = cleaned.set_index("complaint_id")
    assert pd.isna(by_id.loc[5, "state"])
    assert by_id.loc[6, "tag_older_american"] and by_id.loc[6, "tag_servicemember"]
    assert by_id.loc[7, "target_relief"] == 1
    assert by_id.loc[1, "target_relief"] == 0
    assert by_id.loc[1, "month"] == "2026-03"


def test_deduplicate_keeps_earliest():
    cfg = get_config().data
    text = "The same template complaint text was submitted again and again."
    rows = [
        raw_row(
            **{
                "Complaint ID": "10",
                "Date received": "2026-04-01",
                "Consumer complaint narrative": text,
            }
        ),
        raw_row(
            **{
                "Complaint ID": "11",
                "Date received": "2026-03-01",
                "Consumer complaint narrative": text.upper(),
            }
        ),
        raw_row(**{"Complaint ID": "12", "Date received": "2026-03-05"}),
    ]
    cleaned, _ = clean_frame(interim_frame(rows), cfg)
    deduped, dropped = deduplicate(cleaned)
    assert dropped["duplicate_narrative"] == 1
    assert sorted(deduped["complaint_id"]) == [11, 12]  # 11 is the earliest copy
