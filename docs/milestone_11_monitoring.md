# Milestone 11 — Model monitoring and MLflow (Windows CMD)

## What we are building

A model that scored well once can quietly stop working: complaints change, companies
change how they respond, data feeds break. This milestone answers "is the relief-risk model
still fit for use?" for every period since training, including July 2026, which the model
has never seen, and for the live traffic through the API.

| Check | Question | Needs outcomes? |
| --- | --- | --- |
| **Input drift** | Do product, issue, company, state, length... still look like the training months? | No: works the day data arrives |
| **Score drift** | Does the model's score distribution still look like the validation months, where the review threshold was set? | No |
| **Performance** | Is PR-AUC still near the test period's? | Yes |
| **Calibration** | Does the mean predicted relief probability match the observed relief rate? | Yes |
| **Company concept drift** | Has a company changed how often it gives relief? | Yes |
| **Data completeness** | Is the period complete, or still being published? | No |
| **Live traffic** | What did the API serve: score drift, refusals, uncited answers, brief checks? | No |

The drift measure is the **Population Stability Index** (PSI), the industry standard for
scorecards: below 0.10 stable, 0.10–0.25 watch, above 0.25 act (thresholds in
`config.yaml`, `monitoring:`). Outcomes reach the CFPB data about 15 days after a
complaint, so in production the performance checks always lag the drift checks.

## Results (champion `logreg`, real CFPB data)

![Drift by period](images/monitoring_drift.png)

| Period | Data | Rows | Volume | Status | Max input PSI | Score PSI | PR-AUC | Observed relief | Predicted |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Mar 2026 | validation | 18,514 | 122% | warn | 0.026 | 0.001 | 0.548 | 16.4% | 16.7% |
| Apr 2026 | validation | 18,909 | 128% | warn | 0.058 | 0.001 | 0.543 | 16.6% | 17.0% |
| May 2026 | test | 15,222 | 100% | warn | 0.058 | 0.003 | 0.501 | 18.8% | 17.0% |
| Jun 2026 | test | 14,760 | 100% | warn | 0.059 | 0.003 | 0.503 | 19.4% | 16.9% |
| Jul 1-5 | unseen | 2,387 | 97% | warn | 0.092 | 0.005 | 0.491 | 18.5% | 16.7% |
| Jul 6-12 | unseen | 2,913 | 85% | warn | 0.085 | 0.003 | 0.542 | 19.8% | 16.6% |
| Jul 13-19 | unseen | 2,401 | 70% | warn | 0.125 | 0.014 | 0.507 | 20.1% | 17.9% |
| Jul 20-26 | unseen | 834 | 24% | provisional | 2.321 | 0.190 | 0.495 | 20.7% | 20.2% |
| Jul 27-29 | unseen | 422 | 29% | provisional | 2.477 | 0.128 | 0.541 | 18.2% | 20.0% |
| **Jul 1-19 (complete)** | decision | 7,701 | 82% | warn | 0.073 | 0.003 | **0.514** | 19.5% | 17.0% |

**Recommendation from the monitor:** *Watch: overall performance holds, but some companies'
outcomes no longer match the model.*

What the numbers say:

- **The model still ranks well on unseen data.** PR-AUC on the complete July weeks is
  0.514, against 0.502 in the test period (the alert level is 0.05 below that). Scores
  are stable (PSI 0.003).
- **Concept drift is company-specific.** CL Holdings LLC now gives relief in 94% of
  complaints against 1% predicted (126 July complaints); T.S. Holdings 97% vs 5%; Experian
  36% vs 1%. CL Holdings was already flagged in the Milestone 4 test period. The model
  learned these companies' old behaviour from the training months.
- **The model has under-predicted relief slightly since May:** 17% predicted vs 19–20%
  observed. That is inside the 5-point calibration limit but a steady trend, and the
  reason retraining on recent months is the suggested fix.
- **The two late-July weeks are a data artefact, not drift.** Their company PSI is
  above 2 and their score PSI 0.13–0.19, which would trigger "act" alerts. But they hold
  only 24–29% of the usual daily volume, and Citibank and Wells Fargo jump from about 4% to
  13–14% of complaints. The CFPB publishes a complaint once the company has responded (or
  after ~15 days), so the newest days of any download contain mostly fast responders. The
  monitor measures each period's daily volume against the complete test months; below
  60% (`min_completeness`) the period is marked **provisional**, its alerts become
  information, and the decision uses only complete weeks. Without this check the monitor
  would raise a false alarm on every new download.
- **March and April show 122–128% volume** simply because more complaints were filed in
  those months than in May–June; volume above 100% never triggers anything.

![Performance by period](images/monitoring_performance.png)

## Live traffic: replaying July through the API

`scripts\replay_stream.py` sends July complaints, oldest first, through the running API
(`/v1/risk` and `/v1/route`), exactly as an intake system would. Measured on the test
machine: **1,000 complaints in 20 seconds** (about 50 per second, two API calls each). The
API logged 2,000 results to `logs\predictions.jsonl` (no complaint text: a hash, the length
and the outputs), and the monitor compared the live scores with the validation period:
**PSI 0.008, no live alerts.**

The live PSI is only reported from 500 scores up: sampling noise alone gives a PSI of about
(bins − 1) / n, which is 0.09 for 100 scores, a false "watch". A unit test caught this:
150 perfectly stable scores produced a PSI of 0.108.

## MLflow

Each `monitor.py` run is logged to the MLflow experiment **monitoring**, with one step per
period, so the MLflow UI draws PR-AUC, score PSI, input PSI and completeness as trend
lines; the report and charts are attached to the run. The training runs (Milestones 4–6)
and the RAG evaluation (Milestone 8) are in the same tracking store:

| Experiment | From |
| --- | --- |
| `relief-classifier` (also the registered model, alias `champion`) | Milestones 4 and 5 |
| `product-router` | Milestone 6 |
| `rag-eval` | Milestone 8 |
| `monitoring` | Milestone 11 |

## Files added

| File | Purpose |
| --- | --- |
| `src/eip/monitoring/drift.py` | PSI, per-window checks, alert rules, completeness, recommendation |
| `src/eip/monitoring/report.py` | Builds the periods, runs the checks, writes the report and charts |
| `src/eip/monitoring/live.py` | Summary of the API's prediction log |
| `scripts/monitor.py` | Run monitoring, write `reports\monitoring\`, log to MLflow |
| `scripts/replay_stream.py` | Send July complaints through the running API |
| `configs/config.yaml` (`monitoring:`) | Thresholds |
| API `GET /v1/monitoring`, UI page **Monitoring** | The latest report plus live traffic |
| `tests/unit/test_monitoring.py`, `tests/integration/test_monitoring_real.py` | Tests |

## Steps (Command Prompt)

```bat
cd C:\p1\enterprise-intelligence-platform
```

```bat
.venv\Scripts\activate
```

### 1. Run the monitor

```bat
python scripts\monitor.py
```

About a minute. Expected at the end:

```
Decision period Jul 1-19 (complete): status warn
  warn (company concept drift): CL Holdings LLC: observed 94% vs predicted 1% (126 complaints)
  ...
Recommendation: Watch: overall performance holds, but some companies' outcomes no longer ...
Report: ...\reports\monitoring\monitoring_report.md
```

Open `reports\monitoring\monitoring_report.md` in VS Code and press **Ctrl+Shift+V** to see
it with its charts.

### 2. Replay July through the API

Start the API in one terminal:

```bat
python scripts\run_api.py
```

In a second terminal (venv active):

```bat
python scripts\replay_stream.py --limit 1000
```

Expected: `Done: 1000 complaints in ... s. Now run: python scripts\monitor.py`. Then run the
monitor again (step 1): the report gains a "Live API traffic" section.

### 3. See it in the web interface

With the API running, start the UI (`python scripts\run_ui.py`, or double-click
`run_app.bat`) and open the **Monitoring** page.

### 4. See the trends in MLflow

```bat
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --port 5000
```

Open http://127.0.0.1:5000 → experiment **monitoring** → the newest run → **Model
metrics**: `pr_auc` and `score_psi` are drawn per period (step 0 = March … step 8 = last
July week). Stop with **Ctrl+C**.

### 5. Tests

```bat
python -m pytest -q
```

## What would happen in production

The monitor is a batch job, not a service: run `monitor.py` daily or weekly (Windows Task
Scheduler, or cron in Docker). The rules it applies:

| Situation | Action |
| --- | --- |
| PR-AUC 0.05 below the test period | **Retrain** on the most recent labelled months; promote only if it beats the champion on a held-out recent month |
| Input or score PSI > 0.25 on a complete period | **Investigate** before accuracy confirms it: new products, intake form changes, a broken feed |
| Company-level gaps, performance fine | **Watch** and review those companies; retraining absorbs the change |
| Incomplete (provisional) period | Wait for the data to complete; alerts are informational |

Retraining is deliberately not automatic: a person checks why the data changed before a
new model is promoted (`train_ml.py` already compares candidates and registers the
champion in MLflow).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No model at ...relief_champion.joblib` | Train it: `python scripts\train_ml.py` |
| `FileNotFoundError ... prod_stream.parquet` | Build the splits: `python scripts\build_dataset.py` |
| Monitoring page: `No monitoring report yet` | Run `python scripts\monitor.py` first |
| `replay_stream.py`: `Cannot reach the API` | Start the API in another window |
| Live score PSI shows `n/a` | Fewer than 500 scores logged; replay more (`--limit 1000`) |
| Your numbers differ slightly from these | Your champion was trained on your machine; the patterns (company drift, provisional late July) should be the same |
| `mlflow` is not recognized | Activate the venv, or use `python -m mlflow ui ...` |
