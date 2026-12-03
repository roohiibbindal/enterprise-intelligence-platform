# PyTorch relief-risk model (learned text encoder)

Built 2026-12-02T13:44:19+00:00 UTC by `scripts/train_dl.py`. 1,987,363 trainable parameters. Best epoch 5 of 8 run (early stopping). Input preparation 58s, training 22s.

## Comparison with Milestone 4 (same splits, same protocol)

| Model | Validation PR-AUC | Test PR-AUC | Test top-20% capture | Test Brier |
| --- | ---: | ---: | ---: | ---: |
| **pytorch_learned** | 0.5101 | 0.4661 | 45.7% | 0.1386 |
| logreg_categorical (Milestone 4) | 0.5204 | 0.4800 | 47.0% | 0.1298 |
| logreg (Milestone 4) | 0.5451 | 0.5016 | 49.4% | 0.1271 |
| random_forest (Milestone 4) | 0.5045 | 0.4681 | 46.0% | 0.1341 |
| lightgbm (Milestone 4) | 0.5406 | 0.4965 | 48.1% | 0.1349 |

Threshold 0.196, chosen on validation to catch 70% of relief cases. On test it catches 61.2% with precision 0.372, flagging 31.4% of complaints.

## Training history

| Epoch | Train loss | Validation loss | Validation PR-AUC | Seconds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4578 | 0.3800 | 0.4097 | 2 |
| 2 | 0.3498 | 0.3593 | 0.4850 | 3 |
| 3 | 0.3159 | 0.3534 | 0.5079 | 2 |
| 4 | 0.2878 | 0.3682 | 0.5090 | 2 |
| 5 | 0.2624 | 0.3844 | 0.5101 | 2 |
| 6 | 0.2258 | 0.4222 | 0.4985 | 3 |
| 7 | 0.1863 | 0.4695 | 0.4913 | 2 |
| 8 | 0.1480 | 0.5726 | 0.4740 | 2 |

![](training_curves_learned.png)
