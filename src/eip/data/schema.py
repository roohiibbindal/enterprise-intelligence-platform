"""Column contracts for every stage of the data pipeline.

Keeping the column lists in one place means the ingest step, the cleaning step, the
leakage check and the tests all agree on what each stage may contain.
"""

from __future__ import annotations

from collections.abc import Iterable

from eip.exceptions import DataValidationError

# Raw CFPB export header -> snake_case name used everywhere else.
RAW_TO_SNAKE: dict[str, str] = {
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company public response": "company_public_response",
    "Company": "company",
    "State": "state",
    "ZIP code": "zip_code",
    "Tags": "tags",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent_to_company",
    "Company response to consumer": "company_response",
    "Timely response?": "timely_response",
    "Complaint ID": "complaint_id",
}
RAW_COLUMNS: tuple[str, ...] = tuple(RAW_TO_SNAKE)
RAW_NARRATIVE_COLUMN = "Consumer complaint narrative"

# Interim data keeps every raw column (snake_case) so EDA can inspect all of them.
INTERIM_COLUMNS: tuple[str, ...] = tuple(RAW_TO_SNAKE.values())

# Columns that are recorded after the company acts on a complaint, or carry no signal.
# They must never reach a model: the processed splits are built without them, and
# check_leakage() fails the build if any reappears.
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "company_public_response",  # written after the company responds -> leaks the target
        "date_sent_to_company",  # set during processing, after intake
        "timely_response",  # describes the company's response (the outcome)
        "submitted_via",  # constant ("Web") for every narrative row
        "zip_code",  # sparse, partly suppressed, adds privacy risk
    }
)

# Processed split files: intake-time fields, derived fields, target and split label.
PROCESSED_COLUMNS: tuple[str, ...] = (
    "complaint_id",
    "date_received",
    "month",
    "product",
    "sub_product",
    "issue",
    "sub_issue",
    "company",
    "state",
    "tag_older_american",
    "tag_servicemember",
    "narrative",
    "narrative_hash",
    "word_count",
    "redaction_count",
    "company_response",  # source of the target; never used as a feature
    "target_relief",
    "split",
)

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test", "prod_stream")


def validate_raw_columns(columns: Iterable[str], source: str) -> None:
    """Raise if a raw export is missing any expected column.

    Extra columns are allowed (the CFPB may add fields); missing ones are not, because
    every later step depends on them.
    """
    missing = [c for c in RAW_COLUMNS if c not in set(columns)]
    if missing:
        raise DataValidationError(f"{source} is missing expected columns: {missing}")
