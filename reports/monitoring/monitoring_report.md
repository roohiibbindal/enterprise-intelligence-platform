# Model monitoring report

Model `logreg` (trained 2026-12-02), review threshold 0.223, test-period PR-AUC 0.501.

**Recommendation:** Watch: overall performance holds, but some companies' outcomes no longer match the model. Review those companies; retraining on recent months would absorb the change.

PSI: < 0.1 stable, 0.1–0.25 watch, > 0.25 act. Input drift is measured against the training period (Sep 2025–Feb 2026), score drift against validation, performance against the test period.

| Period | Data | Rows | Volume | Status | Max input PSI | Score PSI | Flagged | PR-AUC | Observed relief | Predicted | Alerts |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mar 2026 | validation | 18,514 | 122% | warn | 0.026 (company) | 0.001 | 27.9% | 0.548 | 16.4% | 16.7% | 4 |
| Apr 2026 | validation | 18,909 | 128% | warn | 0.058 (company) | 0.001 | 28.7% | 0.542 | 16.6% | 17.0% | 2 |
| May 2026 | test | 15,222 | 100% | warn | 0.058 (company) | 0.003 | 28.6% | 0.500 | 18.8% | 17.0% | 5 |
| Jun 2026 | test | 14,760 | 100% | warn | 0.059 (company) | 0.003 | 28.5% | 0.502 | 19.4% | 16.8% | 4 |
| Jul 1-5 | unseen | 2,387 | 97% | warn | 0.092 (company) | 0.005 | 29.0% | 0.490 | 18.5% | 16.7% | 1 |
| Jul 6-12 | unseen | 2,913 | 85% | warn | 0.085 (company) | 0.003 | 27.5% | 0.542 | 19.8% | 16.6% | 1 |
| Jul 13-19 | unseen | 2,401 | 70% | warn | 0.125 (company) | 0.012 | 31.0% | 0.505 | 20.1% | 17.9% | 2 |
| Jul 20-26 | unseen | 834 | 24% | provisional | 2.321 (company) | 0.171 | 36.8% | 0.496 | 20.7% | 20.2% | 0 |
| Jul 27-29 | unseen | 422 | 29% | provisional | 2.477 (company) | 0.113 | 36.5% | 0.540 | 18.2% | 19.9% | 0 |
| Jul 1-19 (complete) | decision | 7,701 | 82% | warn | 0.073 (company) | 0.003 | 29.0% | 0.513 | 19.5% | 17.0% | 3 |

*Volume* is rows per day relative to the complete test months. Periods marked *provisional* (and with * in the charts) are incomplete in the source data; their alerts are informational. The last row combines every complete week of new data and is the one the recommendation is based on.

![](drift_by_period.png)

![](performance_by_period.png)

## Alerts for Jul 1-19 (complete)

- **warn** (company concept drift): CL Holdings LLC: observed 94% vs predicted 0% (126 complaints)
- **warn** (company concept drift): T.S. Holdings: observed 97% vs predicted 5% (32 complaints)
- **warn** (company concept drift): Experian Information Solutions Inc.: observed 36% vs predicted 1% (59 complaints)

## Provisional periods (information only)

- **Jul 20-26**: only 24% of the usual daily volume: the source has not published all complaints for these days yet (fast responders arrive first); product PSI 0.170; sub_product PSI 0.253; issue PSI 0.185; sub_issue PSI 0.132; company PSI 2.321; score PSI 0.171 vs validation
- **Jul 27-29**: only 29% of the usual daily volume: the source has not published all complaints for these days yet (fast responders arrive first); product PSI 0.265; sub_product PSI 0.562; issue PSI 0.370; sub_issue PSI 0.250; company PSI 2.477; score PSI 0.113 vs validation

## Input PSI per feature

| Period | word_count | redaction_count | product | sub_product | issue | sub_issue | company | state | tag_older_american | tag_servicemember |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mar 2026 | 0.016 | 0.009 | 0.003 | 0.012 | 0.018 | 0.023 | 0.026 | 0.004 | 0.000 | 0.000 |
| Apr 2026 | 0.033 | 0.008 | 0.008 | 0.023 | 0.017 | 0.016 | 0.058 | 0.004 | 0.000 | 0.001 |
| May 2026 | 0.029 | 0.014 | 0.008 | 0.022 | 0.019 | 0.015 | 0.058 | 0.005 | 0.002 | 0.000 |
| Jun 2026 | 0.043 | 0.027 | 0.020 | 0.029 | 0.034 | 0.024 | 0.059 | 0.008 | 0.006 | 0.000 |
| Jul 1-5 | 0.036 | 0.036 | 0.032 | 0.047 | 0.060 | 0.061 | 0.092 | 0.025 | 0.003 | 0.001 |
| Jul 6-12 | 0.032 | 0.047 | 0.031 | 0.051 | 0.048 | 0.033 | 0.085 | 0.014 | 0.005 | 0.006 |
| Jul 13-19 | 0.048 | 0.033 | 0.030 | 0.049 | 0.061 | 0.039 | 0.125 | 0.024 | 0.004 | 0.001 |
| Jul 20-26 | 0.081 | 0.069 | 0.170 | 0.253 | 0.185 | 0.132 | 2.321 | 0.034 | 0.021 | 0.010 |
| Jul 27-29 | 0.091 | 0.067 | 0.265 | 0.562 | 0.370 | 0.250 | 2.477 | 0.096 | 0.035 | 0.017 |
| Jul 1-19 (complete) | 0.036 | 0.035 | 0.028 | 0.041 | 0.047 | 0.036 | 0.073 | 0.012 | 0.004 | 0.002 |

Outcomes reach CFPB data about 15 days after a complaint, so in production the performance rows fill in weeks after the drift rows.

## Live API traffic (logs/predictions.jsonl)

No predictions logged yet. Use the API or run `python scripts\replay_stream.py` to send July complaints through it.
