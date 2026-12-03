"""Tests for eip.data.ingest and eip.data.download (no network)."""

from __future__ import annotations

import io
import zipfile

import httpx
import pytest

from eip.data.download import download_file, is_valid_zip
from eip.data.ingest import read_narrative_rows
from eip.data.schema import INTERIM_COLUMNS
from eip.exceptions import DataDownloadError, DataValidationError
from tests.conftest import raw_row, write_raw_zip


def test_reads_only_rows_with_narrative(tmp_path):
    rows = [
        raw_row(**{"Complaint ID": "1"}),
        raw_row(**{"Complaint ID": "2", "Consumer complaint narrative": ""}),
        raw_row(**{"Complaint ID": "3", "Consumer complaint narrative": "   "}),
    ]
    zpath = write_raw_zip(tmp_path / "export.zip", rows)
    frame, stats = read_narrative_rows(zpath, chunk_rows=2)  # small chunks on purpose
    assert stats["rows_total"] == 3
    assert stats["rows_with_narrative"] == 1
    assert list(frame.columns) == list(INTERIM_COLUMNS)
    assert frame.loc[0, "complaint_id"] == "1"  # still text at this stage


def test_missing_column_is_rejected(tmp_path):
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("bad.csv", "Date received,Product\n2026-03-01,Credit card\n")
    with pytest.raises(DataValidationError, match="missing expected columns"):
        read_narrative_rows(zpath, chunk_rows=10)


def test_zip_with_two_csvs_is_rejected(tmp_path):
    zpath = write_raw_zip(tmp_path / "two.zip", [raw_row()], extra_csv=True)
    with pytest.raises(DataValidationError, match="exactly one CSV"):
        read_narrative_rows(zpath, chunk_rows=10)


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.csv", "x\n1\n")
    return buf.getvalue()


def test_download_writes_valid_zip(tmp_path):
    payload = _zip_bytes()
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=payload))
    )
    dest = download_file("https://example.test/a.zip", tmp_path / "a.zip", 5, client=client)
    assert is_valid_zip(dest)
    assert not (tmp_path / "a.zip.part").exists()


def test_download_retries_then_fails_cleanly(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=b"not a zip")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(DataDownloadError, match="Could not download"):
        download_file(
            "https://example.test/a.zip",
            tmp_path / "a.zip",
            5,
            retries=2,
            client=client,
            backoff_seconds=0,
        )
    assert len(calls) == 2
    assert not (tmp_path / "a.zip").exists()
    assert not (tmp_path / "a.zip.part").exists()


def test_truncated_zip_is_not_valid(tmp_path):
    path = tmp_path / "cut.zip"
    path.write_bytes(_zip_bytes()[:-30])
    assert not is_valid_zip(path)
