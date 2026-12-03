# Relief-risk model comparison

Built 2026-12-02T13:42:43+00:00 UTC by `scripts/train_ml.py`. Labelled rows: train 58,895, validation 36,605, test 29,137.

**Champion: `logreg`**, chosen on validation PR-AUC. The decision threshold of each model is chosen on validation to catch 70% of relief cases; test metrics use that threshold.

## Test split (May-Jun 2026), scored once

| Model | PR-AUC | ROC-AUC | Brier | Precision | Recall | F1 | Flagged | Top-20% capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_prior | 0.1909 | 0.5000 | 0.1548 | 0.191 | 1.000 | 0.321 | 100.0% | 19.5% |
| logreg_categorical | 0.4800 | 0.7466 | 0.1298 | 0.391 | 0.630 | 0.483 | 30.7% | 47.0% |
| logreg | 0.5016 | 0.7566 | 0.1271 | 0.409 | 0.624 | 0.494 | 29.1% | 49.4% |
| random_forest | 0.4681 | 0.7459 | 0.1341 | 0.361 | 0.626 | 0.458 | 33.1% | 46.0% |
| lightgbm | 0.4965 | 0.7445 | 0.1349 | 0.393 | 0.621 | 0.481 | 30.2% | 48.1% |

## Validation split (Mar-Apr 2026), used for every choice

| Model | PR-AUC | ROC-AUC | Brier | Precision | Recall | F1 | Flagged | Top-20% capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_prior | 0.1653 | 0.5000 | 0.1381 | 0.165 | 1.000 | 0.284 | 100.0% | 20.5% |
| logreg_categorical | 0.5204 | 0.8250 | 0.1069 | 0.383 | 0.700 | 0.495 | 30.2% | 53.4% |
| logreg | 0.5451 | 0.8345 | 0.1040 | 0.402 | 0.700 | 0.511 | 28.8% | 55.9% |
| random_forest | 0.5045 | 0.7991 | 0.1141 | 0.353 | 0.700 | 0.470 | 32.8% | 53.2% |
| lightgbm | 0.5406 | 0.8254 | 0.1123 | 0.393 | 0.700 | 0.503 | 29.5% | 55.0% |

Top-20% capture: share of all relief cases that fall in the 20% of complaints the model scores highest (a random ranking captures 20%).

## Search summary

| Model | Features | Columns | Trials | Search time (s) | Best parameters |
| --- | --- | ---: | ---: | ---: | --- |
| baseline_prior | categorical_only | 634 | 1 | 0.0 | `{}` |
| logreg_categorical | categorical_only | 634 | 6 | 1.2 | `{'C': 1.80599, 'class_weight': None}` |
| logreg | linear | 30,640 | 6 | 131.5 | `{'C': 0.47157, 'class_weight': None}` |
| random_forest | tree | 3,640 | 3 | 640.2 | `{'min_samples_leaf': 3, 'max_features': 'sqrt', 'max_depth': 40, 'class_weight': None}` |
| lightgbm | tree | 3,640 | 8 | 1321.4 | `{'colsample_bytree': 0.5, 'learning_rate': 0.128655, 'min_child_samples': 20, 'num_leaves': 31, 'reg_lambda': 0.0, 'scale_pos_weight': 2.0, 'subsample': 1.0}` |

## Concept-drift check on test: champion calibration by company

Companies with at least 100 labelled test complaints, largest gap between the predicted and observed relief rate first. A large gap means the company's behaviour changed after the training months; Milestone 11 monitors this.

| Company | Rows | Predicted | Observed | Gap |
| --- | ---: | ---: | ---: | ---: |
| CL Holdings LLC | 489 | 0.6% | 93.3% | +92.7% |
| CAINE & WEINER COMPANY, INC. | 115 | 1.8% | 61.7% | +60.0% |
| T.S. Holdings | 114 | 5.2% | 56.1% | +50.9% |
| Experian Information Solutions Inc. | 264 | 0.9% | 23.9% | +22.9% |
| ENCORE CAPITAL GROUP INC. | 478 | 40.5% | 19.9% | -20.6% |
| TRANSUNION INTERMEDIATE HOLDINGS, INC. | 186 | 63.1% | 45.2% | -18.0% |
| HUNTINGTON NATIONAL BANK, THE | 132 | 31.8% | 48.5% | +16.7% |
| PNC Bank N.A. | 216 | 6.5% | 19.0% | +12.5% |

## Charts

![](pr_curves_test.png)

![](calibration_champion.png)

![](shap_top_features.png)
