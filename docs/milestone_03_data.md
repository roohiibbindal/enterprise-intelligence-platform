# Milestone 3 — Data ingestion, cleaning, splitting and EDA (Windows CMD)

## What we are building

A reproducible pipeline that turns the CFPB narrative archive into four leak-free
Parquet files the models will train and test on:

```text
data\raw\*.zip  ->  data\interim\*.parquet  ->  data\processed\{train,validation,test,prod_stream}.parquet
 (8 exports)        (narrative rows only)       (cleaned, deduplicated, split by date)
```

plus a measured data report and an EDA report with charts.

## Why it matters

Models are only as honest as their data split. This milestone guarantees, with an
automatic check that fails the build otherwise, that:

- no complaint or duplicate narrative appears in two splits;
- every split ends before the next begins (no training on the future);
- no column recorded **after** the company responds can reach a model.

## What the data showed, and the decisions it forced

Measured on the eight configured exports (Sep 2025 to Jul 2026):

| Finding | Number | Decision |
| --- | --- | --- |
| Raw complaints / with a narrative | 6,217,159 / 413,855 | Keep narrative rows only |
| Credit-reporting share of narratives | about 70% in Sep–Dec 2025, about 4% from Jan 2026 | Exclude that product (see below) |
| Narratives that duplicate an earlier one (after scope filter) | 18,283 | Keep the earliest copy only |
| Narratives stored as `b'...'` bytes text | about 1,200 | Unwrap |
| Narratives with fewer than 5 real words | 50 | Drop |
| Distinct companies | 2,822 | Encode top-N in Milestone 4 |
| Interim data as Parquet vs CSV | 217 MB vs 602 MB | Parquet everywhere |

**Why credit reporting is excluded.** Credit-reporting complaints are about 94% about the
three credit bureaus, and their narratives almost vanish from the archive after
December 2025. Keeping them would make training data mostly credit-bureau templates while
validation and test have almost none. Excluding them also matches the business case: the
assistant serves banks, lenders and collectors. It is one config line
(`data.exclude_products` in `configs/config.yaml`), so the decision is reversible.

**Leakage columns removed** from processed data: `company_public_response`,
`date_sent_to_company`, `timely_response`, `submitted_via`, `zip_code`.
`reports\eda\eda_summary.md` section 5 shows why.

## Files in this milestone

| File | Purpose |
| --- | --- |
| `src/eip/data/schema.py` | Column contracts for raw, interim and processed data; forbidden columns |
| `src/eip/data/download.py` | Streaming download with retries, `.part` files and ZIP integrity check |
| `src/eip/data/ingest.py` | Chunked CSV reading inside each ZIP; keeps narrative rows; writes interim Parquet |
| `src/eip/data/clean.py` | Scope filter, text cleanup, typing, target, derived fields, deduplication |
| `src/eip/data/split.py` | Date-window split, exact per-month training cap, leakage check |
| `src/eip/data/pipeline.py` | Orchestrates the build and writes the data report |
| `src/eip/data/eda.py` | EDA tables and charts |
| `scripts/download_data.py` | Command: download the exports |
| `scripts/build_dataset.py` | Command: build the processed splits |
| `scripts/eda_report.py` | Command: write `reports/eda/` |
| `notebooks/01_eda.ipynb` | Interactive EDA using the same functions |
| `configs/config.yaml` | New keys: `exclude_products`, `min_informative_words`, `download_timeout_seconds` |
| `tests/unit/test_data_*.py`, `tests/integration/test_build_dataset.py` | 25 new tests |

## How the processed data looks

Each processed file has these columns: `complaint_id`, `date_received`, `month`,
`product`, `sub_product`, `issue`, `sub_issue`, `company`, `state`,
`tag_older_american`, `tag_servicemember`, `narrative`, `narrative_hash`,
`word_count`, `redaction_count`, `company_response`, `target_relief`, `split`.

`target_relief` is 1 for monetary or non-monetary relief, 0 for "Closed with
explanation", and empty for unresolved outcomes ("Untimely response", "In progress").
`company_response` is kept only as the source of the target and is never a model input.

## Steps

Open the project in VS Code, open the terminal (**Ctrl + `**) and check that the prompt
shows `(.venv)`. Each line below is a separate command.

### 1. Copy in the new files

Unzip the Milestone 3 zip over your project folder (`C:\p1\enterprise-intelligence-platform`)
and choose **Replace the files in the destination**. Your `.venv`, `.env` and `data\`
folders are not in the zip, so they stay as they are.

Re-register the package so the new modules are picked up:

```bat
pip install -e . --no-deps
```

### 2. Run the tests

```bat
pytest -m "not smoke"
```

Expected: `45 passed, 23 deselected`. These tests use small fixture files and need no
internet.

### 3. Download the data

```bat
python scripts\download_data.py
```

Downloads 8 files (about 258 MB) into `data\raw\`, with a progress bar per file. Running it
again skips files already downloaded. Expected last line:

```text
8 files ready in C:\p1\enterprise-intelligence-platform\data\raw (258 MB)
```

### 4. Build the dataset

```bat
python scripts\build_dataset.py
```

Reads each ZIP in chunks, cleans, deduplicates, splits and checks for leakage. On the test
machine it took about 1 minute and peaked at about 1.7 GB of RAM. Expected final lines:

```text
train         60000 rows  2025-09-01..2026-02-28  relief rate 17.3%
validation    37423 rows  2026-03-01..2026-04-30  relief rate 16.5%
test          29982 rows  2026-05-01..2026-06-30  relief rate 19.1%
prod_stream    8957 rows  2026-07-01..2026-07-29  relief rate 19.6%
Leakage check passed. Report: ...\reports\data
```

If your numbers differ, tell me: the archive files are fixed, so they should match exactly.

### 5. Generate the EDA report

```bat
python scripts\eda_report.py
```

Writes four charts and `eda_summary.md` into `reports\eda\`. In VS Code, open
`reports\eda\eda_summary.md` and press **Ctrl+Shift+V** to see it with the charts.

### 6. (Optional) Explore in the notebook

Open `notebooks\01_eda.ipynb`, pick the `.venv` kernel in the top-right corner, and click
**Run All**.

### 7. Commit

```bat
git add .
git status
git commit -m "Milestone 3: data pipeline, leakage checks and EDA"
```

`git status` must not list anything under `data\` except `.gitkeep` files. The reports
(`reports\data`, `reports\eda`) are committed on purpose: they are your evidence.

## Validation checklist

- [ ] `pytest -m "not smoke"` shows 45 passed
- [ ] `build_dataset.py` ends with "Leakage check passed" and the four split lines above
- [ ] `reports\eda\` contains 4 PNG charts and `eda_summary.md`
- [ ] Commit made; no data files committed

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Attempt 1/3 ... failed` then success | Temporary network error | Nothing; the retry handled it |
| `Could not download ...` after 3 attempts | Network or firewall blocks `files.consumerfinance.gov` | Download the ZIP in a browser from the URL in the error, save it to `data\raw\` with the same name, re-run step 3 |
| `Raw file not found` in step 4 | Step 3 not finished | Run `python scripts\download_data.py` |
| `missing expected columns` | A file is not a CFPB export, or is corrupted | Delete it from `data\raw\` and re-run step 3 |
| `MemoryError` during step 4 | Other programs using RAM | Close browsers and other apps; or lower `csv_chunk_rows` in `configs\config.yaml` to `50000` |
| `ModuleNotFoundError: No module named 'eip.data.pipeline'` | Package not re-registered | Run `pip install -e . --no-deps` |
| EDA charts not shown in the Markdown preview | Preview opened on the wrong file | Open `reports\eda\eda_summary.md` itself, then Ctrl+Shift+V |
| Notebook asks for a kernel | No interpreter chosen | Click **Select Kernel** and choose `.venv` |
