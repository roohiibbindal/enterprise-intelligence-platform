# Product router (task B)

Built 2026-12-02T15:50:08+00:00 UTC by `scripts/train_nlp.py`. Input: narrative text only. Rows: train 60,000, validation 37,423, test 29,982.

**Champion: `tfidf_linearsvc`**, chosen on validation macro-F1.

| Model | Best parameters | Validation macro-F1 | Test macro-F1 | Test accuracy | Test top-2 accuracy | Search time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tfidf_linearsvc | `{'C': 0.3, 'class_weight': 'balanced'}` | 0.7523 | 0.7511 | 0.8280 | 0.9222 | 280.8 |
| tfidf_logreg | `{'C': 3.0, 'class_weight': 'balanced'}` | 0.7409 | 0.7409 | 0.8186 | 0.9266 | 210.8 |
| minilm_logreg | `{'C': 10.0, 'class_weight': None}` | 0.6940 | 0.6911 | 0.7862 | 0.9109 | 71.9 |

Top-2 accuracy: the right product is the router's first or second suggestion.

## Champion per product (test)

| Product | Precision | Recall | F1 | Test complaints |
| --- | ---: | ---: | ---: | ---: |
| Debt collection | 0.910 | 0.900 | 0.905 | 8,079 |
| Checking or savings account | 0.800 | 0.799 | 0.799 | 6,306 |
| Credit card | 0.862 | 0.816 | 0.838 | 5,781 |
| Money transfer, virtual currency, or money service | 0.668 | 0.733 | 0.699 | 2,756 |
| Mortgage | 0.932 | 0.942 | 0.937 | 2,284 |
| Vehicle loan or lease | 0.812 | 0.861 | 0.836 | 1,644 |
| Payday loan, title loan, personal loan, or advance loan | 0.642 | 0.678 | 0.659 | 1,286 |
| Student loan | 0.913 | 0.904 | 0.908 | 1,125 |
| Prepaid card | 0.488 | 0.493 | 0.491 | 428 |
| Debt or credit management | 0.484 | 0.403 | 0.439 | 293 |

![](router_confusion_test.png)
