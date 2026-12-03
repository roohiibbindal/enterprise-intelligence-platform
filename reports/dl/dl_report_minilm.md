# PyTorch relief-risk model (minilm text encoder)

Built 2026-12-02T14:12:50+00:00 UTC by `scripts/train_dl.py`. 2,085,667 trainable parameters. Best epoch 4 of 7 run (early stopping). Input preparation 1682s, training 20s.

## Comparison with Milestone 4 (same splits, same protocol)

| Model | Validation PR-AUC | Test PR-AUC | Test top-20% capture | Test Brier |
| --- | ---: | ---: | ---: | ---: |
| **pytorch_minilm** | 0.5160 | 0.4725 | 47.5% | 0.1340 |
| logreg_categorical (Milestone 4) | 0.5204 | 0.4800 | 47.0% | 0.1298 |
| logreg (Milestone 4) | 0.5451 | 0.5016 | 49.4% | 0.1271 |
| random_forest (Milestone 4) | 0.5045 | 0.4681 | 46.0% | 0.1341 |
| lightgbm (Milestone 4) | 0.5406 | 0.4965 | 48.1% | 0.1349 |

Threshold 0.191, chosen on validation to catch 70% of relief cases. On test it catches 62.2% with precision 0.388, flagging 30.6% of complaints.

## Training history

| Epoch | Train loss | Validation loss | Validation PR-AUC | Seconds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4158 | 0.3720 | 0.4426 | 3 |
| 2 | 0.3404 | 0.3554 | 0.4998 | 3 |
| 3 | 0.3098 | 0.3530 | 0.5145 | 3 |
| 4 | 0.2808 | 0.3719 | 0.5160 | 2 |
| 5 | 0.2554 | 0.3909 | 0.5072 | 2 |
| 6 | 0.2171 | 0.4306 | 0.5023 | 3 |
| 7 | 0.1775 | 0.4955 | 0.4810 | 3 |

![](training_curves_minilm.png)
