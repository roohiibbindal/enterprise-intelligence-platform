# Entity extraction (task C)

Extractor run on 1,000 test narratives (53.7 narratives/s on this machine).

| Entity type | Narratives with at least one | Mentions per narrative |
| --- | ---: | ---: |
| MONEY | 49.9% | 1.69 |
| REGULATION | 18.0% | 0.51 |
| ACCOUNT_TYPE | 32.4% | 0.75 |
| ORG | 69.6% | 3.47 |

## Most cited regulations

| Regulation | Mentions |
| --- | ---: |
| FCRA | 188 |
| FDCPA | 144 |
| Regulation E (EFTA) | 64 |
| TILA / Regulation Z | 26 |
| FCBA | 24 |
| UDAAP | 14 |
| GLBA | 11 |
| RESPA | 11 |
| SCRA | 9 |
| ECOA | 8 |

## Share of narratives citing any regulation, by product

| Product | Share |
| --- | ---: |
| Debt or credit management | 54.5% |
| Debt collection | 33.7% |
| Mortgage | 16.9% |
| Payday loan, title loan, personal loan, or advance loan | 16.2% |
| Vehicle loan or lease | 12.1% |
| Student loan | 11.8% |
| Checking or savings account | 11.1% |
| Credit card | 10.3% |
| Money transfer, virtual currency, or money service | 3.7% |
| Prepaid card | 0.0% |

## Evaluation against hand labels

Not available yet: no labelled narratives in `data/labels/ner_labels.jsonl`. Run `python scripts\label_ner.py`, then `python scripts\train_nlp.py --ner-only`.
