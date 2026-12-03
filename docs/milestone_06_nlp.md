# Milestone 6 — NLP: product routing and entity extraction (Windows CMD)

## What we are building

Two NLP capabilities a complaint analyst uses on every new complaint:

1. **Product routing (task B):** read the narrative and suggest which product team should
   handle it, with a ranked second and third choice.
2. **Entity extraction (task C):** pull out the dollar amounts, laws and regulations,
   account types and organizations mentioned in the narrative.

Both feed later milestones: the API returns them with each prediction, and the RAG
assistant (Milestone 8) uses the regulations found to retrieve the right policy text.

## Text preprocessing

`src/eip/nlp/preprocess.py` defines two levels, used everywhere:

| Function | Output | Used by |
| --- | --- | --- |
| `normalize_text` | Unicode NFKC, plain quotes and dashes, `b'...'` artifacts and escaped `\n` removed, whitespace collapsed. Case, `XXXX` and `{$...}` kept | Entity extraction, display |
| `model_text` | `normalize_text` + lowercase, `{$...}` → `moneyamount`, `XXXX` → `redacted` | TF-IDF models |

## Product routing

The router sees **only the narrative**. Sub-product, issue and sub-issue come from the same
intake form and would give the answer away.

Ten products, imbalanced (debt collection 27–32% of complaints, debt/credit management 1%).
The metric is **macro-F1**, where every product team counts equally, however small. Every
choice uses validation; test is scored once.

| Router | Best parameters (validation) | Validation macro-F1 | Test macro-F1 | Test accuracy | Test top-2 accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| **TF-IDF + linear SVM** (champion) | C=0.3, balanced | **0.752** | **0.751** | **82.8%** | 92.2% |
| TF-IDF + logistic regression | C=3, balanced | 0.741 | 0.741 | 81.9% | 92.7% |
| MiniLM embeddings + logistic regression (optional) | C=10, unweighted | 0.694 | 0.691 | 78.6% | 91.1% |

What the numbers say:

- **Bag-of-words beats frozen sentence embeddings for routing.** Product names, fees and
  account words are strong lexical signals; a 384-number sentence summary (cut at 128
  tokens) loses some of them. MiniLM's best C was the largest one searched, so it might
  gain slightly from a wider grid, but not the 0.06 it trails by.
- **Class weighting fixed the small teams.** The first run, without it, had test macro-F1
  0.733, with prepaid-card recall 0.33 and debt/credit-management recall 0.28. With
  `class_weight="balanced"` (chosen on validation) those rose to 0.49 and 0.40, and overall
  accuracy rose too.
- **The errors are understandable.** In the confusion matrix
  (`reports/nlp/router_confusion_test.png`), prepaid-card complaints go to checking (25%)
  or money transfer (17%), money transfer goes to checking (20%), and debt/credit management
  goes to debt collection (26%). These products overlap in real life.
- **Top-2 accuracy is 92%:** if the UI shows two suggestions, the right team is almost
  always one of them.

## Entity extraction

`src/eip/nlp/ner.py` combines rules for what must be exact with spaCy's pretrained model
for open-ended names:

| Type | Method | Example → canonical |
| --- | --- | --- |
| `MONEY` | Regex on CFPB's `{$...}` format | `{$1,200.00}` → `1200.00` |
| `REGULATION` | spaCy `EntityRuler`, 11 laws and 4 FCRA sections, case-insensitive | `Fair Credit Reporting Act` → `FCRA`; `Reg E` → `Regulation E (EFTA)` |
| `ACCOUNT_TYPE` | `EntityRuler`, 13 types | `car loan` → `auto loan` |
| `ORG` | `en_core_web_sm`, with redaction-only matches removed | `Wells Fargo` |

The ruler runs before the statistical NER, so rules win. PERSON, GPE and DATE are not kept:
in CFPB narratives they are almost always redacted. Before filtering, spaCy tagged many
`XXXX` tokens as organizations or people.

Measured on 1,000 test narratives:

| Entity type | Narratives with at least one | Mentions per narrative |
| --- | ---: | ---: |
| MONEY | 49.9% | 1.69 |
| REGULATION | 18.0% | 0.51 |
| ACCOUNT_TYPE | 32.4% | 0.75 |
| ORG | 69.6% | 3.47 |

FCRA (188 mentions) and FDCPA (144) are the most cited laws. 54.5% of debt/credit-management
narratives and 33.7% of debt-collection narratives cite at least one regulation. Speed: about
52 narratives/s on the test machine, fine for scoring complaints one at a time.

### Accuracy: needs your labels

Precision and recall need human-checked labels, and **none exist yet**. No NER accuracy
number is claimed until you have labelled the sample. ORG at 3.47 mentions per narrative
suggests the small spaCy model produces false positives; the evaluation will show how many.

`scripts\label_ner.py` takes 50 fixed test narratives and walks you through them one at a
time in the terminal. The screen looks like this (an invented example, not a real complaint):

```text
[3/50] complaint 1234567 (pre-annotated)
I disputed the {$450.00} charge on my credit card under the Fair Credit Billing Act ...
Entities:
  1. MONEY        {$450.00}
  2. ACCOUNT_TYPE credit card
  3. REGULATION   Fair Credit Billing Act
  4. ORG          Synchrony
>
```

| Type | To |
| --- | --- |
| Enter | Accept the list as shown and move on |
| `d 4` (or `d 2 4`) | Delete entities by number |
| `a o Capital One` | Add an entity: `m` MONEY, `r` REGULATION, `t` ACCOUNT_TYPE, `o` ORG |
| `s` | Skip this narrative |
| `q` | Save and stop (run the script again to continue) |

The rule for each type: label every dollar amount; every law or regulation named or
abbreviated; every account type (checking account, credit card, mortgage, auto loan ...);
and every company or organization named (not `XXXX`).

`--blind` starts from an empty list for each narrative, so you are not anchored by the
model's suggestions. It is slower but gives a less biased score; the report records which
mode you used.

## Files in this milestone

| File | Purpose |
| --- | --- |
| `src/eip/nlp/preprocess.py` | `normalize_text`, `model_text` |
| `src/eip/nlp/classify.py` | Router training, evaluation, confusion matrix, `route()` |
| `src/eip/nlp/ner.py` | `EntityExtractor`, canonical names, entity-level evaluation |
| `src/eip/nlp/labeling.py` | Labelling sample and the interactive session |
| `src/eip/nlp/ner_report.py` | NER statistics and the evaluation report |
| `scripts/train_nlp.py` | Command: train routers, write both reports, or route one text |
| `scripts/label_ner.py` | Command: label entities |
| `configs/config.yaml` | New `nlp:` section |
| `tests/unit/test_nlp.py`, `tests/unit/test_labeling.py`, `tests/integration/test_router.py` | 18 new tests |

## Steps

In the VS Code terminal with `(.venv)` active. Each line is a separate command.

### 1. Copy in the new files

Unzip the Milestone 6 zip over `C:\p1\enterprise-intelligence-platform`, choose
**Replace**, then:

```bat
pip install -e . --no-deps
pytest -m "not smoke"
```

Expected: `99 passed, 24 deselected`.

### 2. Train the routers and build the reports

```bat
python scripts\train_nlp.py
```

About 11 minutes on the test machine (2 cores): TF-IDF about 1 min, linear SVM search
about 5 min, logistic-regression search about 3.5 min, NER report about 30 s. Expected final
lines:

```text
tfidf_linearsvc  val macro-F1 0.7523 | test macro-F1 0.7511 | accuracy 0.8280 | top-2 0.9222
tfidf_logreg     val macro-F1 0.7409 | test macro-F1 0.7409 | accuracy 0.8186 | top-2 0.9266
Router champion: tfidf_linearsvc
NER on 1000 test narratives: share with entity {'MONEY': 0.499, 'REGULATION': 0.18, ...}
No hand labels yet: run python scripts\label_ner.py
```

If you ran the optional MiniLM variant in Milestone 5, `--with-embeddings` adds the third
router from the cached embeddings.

### 3. Try it on your own text

```bat
python scripts\train_nlp.py --route "Navy Federal charged me a {$35.00} overdraft fee on my checking account and refused to refund it under Reg E"
```

This prints three product suggestions with scores, and the entities with their canonical
names.

### 4. Label entities (about 30–45 minutes for 50 narratives)

```bat
python scripts\label_ner.py
```

You can stop with `q` at any time and continue later with the same command. When done:

```bat
python scripts\train_nlp.py --ner-only
```

The bottom of `reports\nlp\ner_report.md` then shows precision, recall and F1 per entity
type.

### 5. Commit

```bat
git add .
git commit -m "Milestone 6: product router, entity extraction, labelling tool"
```

`data\labels\ner_labels.jsonl` is not committed (`data\` is ignored). Keep a copy if you
want to reuse your labels.

## Validation checklist

- [ ] `pytest -m "not smoke"` shows 99 passed
- [ ] `train_nlp.py` shows the router table above with `tfidf_linearsvc` as champion
- [ ] `--route` prints sensible suggestions and entities for your own sentence
- [ ] 50 narratives labelled and `--ner-only` prints precision/recall/F1

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Can't find model 'en_core_web_sm'` | spaCy model missing | `pip install -r requirements.txt` (the model is pinned there) |
| `No router at ...product_router.joblib` | Step 2 not run | `python scripts\train_nlp.py` |
| Labelling text runs off the screen | Narrow terminal | Make the VS Code terminal panel wider, or drag it to the editor area |
| Typed the wrong command while labelling | Any input is validated | An error message is shown and nothing changes; type again |
| Want to redo the labels | Start over | `python scripts\label_ner.py --new` (or `--new --blind`) |
| `--blind` ignored | A sample already exists | Use `--new --blind` to draw a new blind sample |
| `--with-embeddings` starts a long encoding | No MiniLM cache from Milestone 5 | Leave the flag out; it is optional |
