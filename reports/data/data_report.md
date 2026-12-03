# Data report

Built 2026-12-02T10:05:40+00:00 UTC. Every number below is measured by `scripts/build_dataset.py`.

## Funnel

| Step | Rows |
| --- | ---: |
| Raw complaints in the exports | 6,217,159 |
| With a narrative | 413,855 |
| After scope filter and cleaning | 198,285 |
| After deduplication | 180,002 |

## Rows removed, by reason

| Reason | Rows |
| --- | ---: |
| duplicate_complaint_id | 0 |
| duplicate_narrative | 18,283 |
| excluded_product | 215,520 |
| invalid_date_or_id | 0 |
| outside_split_windows | 0 |
| too_few_informative_words | 50 |

## Splits

| Split | Rows | Dates | Rows with target | Relief rate | Median words |
| --- | ---: | --- | ---: | ---: | ---: |
| train | 60,000 | 2025-09-01 to 2026-02-28 | 58,895 | 17.3% | 169 |
| validation | 37,423 | 2026-03-01 to 2026-04-30 | 36,605 | 16.5% | 188 |
| test | 29,982 | 2026-05-01 to 2026-06-30 | 29,137 | 19.1% | 198 |
| prod_stream | 8,957 | 2026-07-01 to 2026-07-29 | 8,732 | 19.6% | 199 |

Training rows before the 60,000-row cap: 103,640 (sampled in proportion to each month, seed 42).

## Leakage check

Passed: no complaint ID or narrative appears in two splits, every split ends before the next begins, and no post-outcome column is present.
