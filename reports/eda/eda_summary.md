# Exploratory data analysis

All numbers are computed by `scripts/eda_report.py` from the interim and processed data.

## 1. Scope: credit reporting vs other products (narrative rows, before cleaning)

![](01_scope_break.png)

| month | credit_reporting | other | credit_reporting_share |
| --- | --- | --- | --- |
| 2025-09 | 58449.0 | 23211.0 | 0.716 |
| 2025-10 | 55819.0 | 20342.0 | 0.733 |
| 2025-11 | 57432.0 | 20699.0 | 0.735 |
| 2025-12 | 38876.0 | 17634.0 | 0.688 |
| 2026-01 | 862.0 | 21365.0 | 0.039 |
| 2026-02 | 513.0 | 11611.0 | 0.042 |
| 2026-03 | 816.0 | 20824.0 | 0.038 |
| 2026-04 | 793.0 | 20259.0 | 0.038 |
| 2026-05 | 746.0 | 16782.0 | 0.043 |
| 2026-06 | 751.0 | 16069.0 | 0.045 |
| 2026-07 | 463.0 | 9539.0 | 0.046 |

## 2. Relief rate by month

![](02_relief_by_month.png)

| month | relief_rate | rows | split |
| --- | --- | --- | --- |
| 2025-09 | 0.1958 | 11635 | train |
| 2025-10 | 0.1681 | 10569 | train |
| 2025-11 | 0.1712 | 11018 | train |
| 2025-12 | 0.1643 | 9362 | train |
| 2026-01 | 0.169 | 11340 | train |
| 2026-02 | 0.1654 | 6076 | train |
| 2026-03 | 0.1643 | 18514 | validation |
| 2026-04 | 0.1664 | 18909 | validation |
| 2026-05 | 0.1878 | 15222 | test |
| 2026-06 | 0.1941 | 14760 | test |
| 2026-07 | 0.1955 | 8957 | prod_stream |

## 3. Relief rate by product (train)

![](03_relief_by_product.png)

| product | relief_rate | rows |
| --- | --- | --- |
| Credit card | 0.2712 | 10960 |
| Debt collection | 0.203 | 18585 |
| Checking or savings account | 0.1776 | 11229 |
| Prepaid card | 0.1559 | 962 |
| Debt or credit management | 0.1222 | 581 |
| Money transfer, virtual currency, or money service | 0.1158 | 5689 |
| Vehicle loan or lease | 0.0795 | 3285 |
| Payday loan, title loan, personal loan, or advance loan | 0.0571 | 2240 |
| Mortgage | 0.044 | 3952 |
| Student loan | 0.0191 | 1412 |

## 4. Narrative length (words)

![](04_word_counts.png)

|  | p10 | p50 | p90 | p99 | max |
| --- | --- | --- | --- | --- | --- |
| train | 44 | 169 | 429 | 1054 | 5765 |
| validation | 53 | 188 | 442 | 1032 | 5004 |
| test | 54 | 198 | 489 | 1132 | 5347 |
| prod_stream | 53 | 199 | 511 | 1244 | 4997 |

## 5. Why post-outcome columns are excluded

These columns are recorded after the company responds, so they do not exist when a new complaint arrives and cannot be model inputs. Some of their values are also associated with the outcome, as the relief rates below show.

### Timely response?

| value | relief_rate | rows |
| --- | --- | --- |
| Yes | 0.187 | 191502 |
| No | 0.059 | 2930 |

### Company public response (top 6 values)

| value | relief_rate | rows |
| --- | --- | --- |
| (empty) | 0.172 | 129332 |
| Company has responded to the consumer and the CFPB and chooses not to provide a public response | 0.222 | 54251 |
| Company believes it acted appropriately as authorized by contract or law | 0.171 | 8639 |
| Company believes the complaint provided an opportunity to answer consumer's questions | 0.038 | 609 |
| Company disputes the facts presented in the complaint | 0.056 | 521 |
| Company believes complaint caused principally by actions of third party outside the control or direction of the company | 0.027 | 299 |
