# Milestone 4 — ML models, tuning, evaluation and MLflow (Windows CMD)

## What we are building

The relief-risk model (task A): given a new complaint, how likely is it to end with
monetary or non-monetary relief? Five candidates are trained, tuned and compared under
one protocol. The best one is saved as a reusable prediction pipeline, explained with
SHAP, and registered in MLflow as the `champion`.

## Why it matters

A complaint team can only review some complaints closely. A good ranking puts the
complaints most likely to need relief at the top of the queue. The comparison also
answers two interview questions with measured numbers: *does the narrative text add
value beyond the intake form?*, and *is a boosted tree worth it over a linear model?*

## The protocol (identical for every model)

1. Feature transformers are fitted on **train** only, then applied to validation and test.
2. Random search: each candidate is fitted on train and scored on **validation** (PR-AUC).
3. The decision threshold is chosen on **validation**: the highest score that still
   catches 70% of relief cases (`ml.target_recall`).
4. **Test** is scored once, at the end, for the comparison table.
5. The champion is the best **validation** PR-AUC. Test results never influence a choice.

**Why PR-AUC.** Only about 17–19% of complaints end in relief, so accuracy would reward a
model that never predicts relief. PR-AUC measures how well relief cases are ranked
above the rest. A random ranking scores the relief rate itself.

## Models

| Model | Features | Role |
| --- | --- | --- |
| `baseline_prior` | none (always the training relief rate) | Floor every model must beat |
| `logreg_categorical` | intake categories + company (392 columns) | Ablation: what can be done without the text |
| `logreg` | + TF-IDF words and phrases (30,000) + narrative statistics | Strong linear model |
| `random_forest` | compact TF-IDF (3,000) + categories + statistics | Bagged trees |
| `lightgbm` | compact TF-IDF (3,000) + categories + statistics | Gradient-boosted trees |

Text preprocessing replaces `{$1,200.00}` amounts with one token (`moneyamount`) and
`XXXX` redactions with `redacted`, so neither floods the vocabulary. Narrative
statistics: word count, redaction density, number and size of dollar amounts, and the
"Older American" and "Servicemember" tags. Company is one-hot encoded for the 50 most
frequent companies; every other company shares one "other" column. Tree models get a
smaller vocabulary, which is faster to train and makes each SHAP explanation point to
a readable word.

## Results (measured; your run should match)

Test split (May–Jun 2026). The threshold for each model was chosen on validation to
catch 70% of relief cases. These are the results after the Milestone 5 company-coverage
fix (all companies with at least 20 training complaints get their own feature).

| Model | Validation PR-AUC | Test PR-AUC | Test ROC-AUC | Test top-20% capture | Test precision at threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline_prior | 0.165 | 0.191 | 0.500 | 19.5% | 0.191 |
| logreg_categorical | 0.520 | 0.480 | 0.747 | 47.0% | 0.391 |
| **logreg** (champion) | **0.545** | **0.502** | **0.757** | **49.4%** | **0.409** |
| random_forest | 0.505 | 0.468 | 0.746 | 46.0% | 0.361 |
| lightgbm | 0.541 | 0.497 | 0.745 | 48.1% | 0.393 |

Full tables, the search summary and the charts are in `reports/ml/model_comparison.md`.

What the numbers say:

- **Every real model is far above the floor.** A random ranking catches 20% of relief
  cases in the top 20% of the queue; the champion catches 49%, about 2.5 times as many.
- **Company history is the strongest signal.** Intake categories plus company alone reach
  0.480 test PR-AUC.
- **The narrative text adds value on top.** Adding the text raises test PR-AUC from 0.480 to
  0.502 (logistic regression both times).
- **A tuned linear model beats the tree models here.** Logistic regression wins on
  validation (and on test), so it is the champion. Sparse text features with many
  one-hot companies suit a linear model well.
- **Calibration breaks where companies changed behaviour.** The report's drift table shows
  CL Holdings LLC went from 0% relief in training to 93% in the test months (489
  complaints), so the model predicted under 1% for them. Milestone 11's monitoring is
  designed to catch exactly this.
- **Validation and test differ** (validation PR-AUC about 0.04 higher) partly because of
  that drift and partly because the test months have a higher relief rate (19.1% vs 16.5%).

Two changes were made after measuring, both documented:

- **Company coverage (found in Milestone 5).** The first version one-hot encoded only the
  top 50 companies. Giving the same logistic regression all 292 companies with at least 20
  training complaints raised test PR-AUC from 0.443 to 0.501. `ml.top_company_count` is now
  `null` (no cap). The first-run results were: LightGBM champion, 0.442 test PR-AUC.
- **Random-forest search.** Its slowest settings (`min_samples_leaf=1`,
  `max_features="log2"`) took up to 5 minutes per fit without scoring best on validation,
  so they were dropped from the search space.

## Files in this milestone

| File | Purpose |
| --- | --- |
| `src/eip/features/text.py` | Text preprocessing, amount parsing, `NarrativeStats` transformer |
| `src/eip/features/build.py` | Feature transformers (`categorical_only`, `linear`, `tree`), readable feature names |
| `src/eip/ml/models.py` | The five model specs and their search spaces |
| `src/eip/ml/evaluate.py` | Metrics, threshold choice, calibration-gap table, charts |
| `src/eip/ml/train.py` | The protocol above, MLflow logging, bundles, reports |
| `src/eip/ml/predict.py` | Load a model bundle; validate and score complaint records |
| `src/eip/ml/explain.py` | SHAP values per prediction and globally, with readable names |
| `src/eip/tracking/mlflow_utils.py` | MLflow store setup, registry and `champion` alias |
| `scripts/train_ml.py` | Command: train everything |
| `scripts/predict_one.py` | Command: score one complaint and show why |
| `configs/config.yaml` | New `ml:` section (threshold target, vocabulary sizes, search budgets) |
| `tests/...` | 27 new tests (features, metrics, prediction, explanations, end-to-end training) |

Outputs (not committed except `reports/ml`): `artifacts/models/*.joblib` (one bundle per
model plus `relief_champion.joblib`), `artifacts/mlflow.db` and `artifacts/mlflow/`
(MLflow store), and `reports/ml/` (comparison report and charts).

## Steps

In VS Code, open the terminal (**Ctrl + `**) and check that it shows `(.venv)`. Each
line is a separate command.

### 1. Copy in the new files

Unzip the Milestone 4 zip over `C:\p1\enterprise-intelligence-platform` and choose
**Replace the files in the destination**. Then:

```bat
pip install -e . --no-deps
```

### 2. Run the tests

```bat
pytest -m "not smoke"
```

Expected: `72 passed, 23 deselected`. It takes about a minute, mostly for the
end-to-end training test on small synthetic data.

### 3. Train the models

Close your browser and other heavy apps first. Peak memory was about 4 GB on the test machine.

```bat
python scripts\train_ml.py
```

On the test machine (2 CPU cores) the full run took 20–38 minutes, depending on what else
was running; on your laptop the first run took 39 minutes. Peak memory was about 4 GB.

Each search trial prints one line, so you can watch progress. Expected final lines:

```text
model                val PR-AUC test PR-AUC test top20
baseline_prior           0.1653     0.1909      19.5%
logreg_categorical       0.5204     0.4800      47.0%
logreg                   0.5451     0.5016      49.4%
random_forest            0.5045     0.4681      46.0%
lightgbm                 0.5406     0.4965      48.1%
Champion: logreg (registered version ...)
```

To train only some models, for example while experimenting:

```bat
python scripts\train_ml.py --models logreg lightgbm --no-register
```

### 4. Read the report

Open `reports\ml\model_comparison.md` and press **Ctrl+Shift+V**. It contains the test
and validation tables, the search summary, the company drift check, and three charts:
precision-recall curves, calibration, and the SHAP top features.

### 5. Score one complaint

```bat
python scripts\predict_one.py --from-test 0
```

This prints the narrative, the relief probability, whether it would be flagged for
review, the actual outcome, and the six features that moved the score most.

To try your own text:

```bat
python scripts\predict_one.py --text "I was charged an overdraft fee twice and the bank refused to refund it" --product "Checking or savings account"
```

### 6. Look at MLflow

```bat
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --port 5000
```

Open http://127.0.0.1:5000 in your browser. The experiment `relief-classifier` has one run
per model (parameters, validation and test metrics, the search trials, the saved model).
Under **Models**, `relief-classifier` has a version with the alias `champion`. Press
**Ctrl+C** in the terminal to stop the UI.

### 7. Commit

```bat
git add .
git commit -m "Milestone 4: relief-risk models, evaluation, SHAP and MLflow registry"
```

Model files and the MLflow store stay out of Git (`artifacts/` is ignored); the
`reports\ml` folder is committed as evidence.

## Validation checklist

- [ ] `pytest -m "not smoke"` shows 72 passed
- [ ] `train_ml.py` ends with `Champion: logreg` and the table above
- [ ] `predict_one.py --from-test 0` prints a probability and six reasons
- [ ] MLflow UI shows five runs and the `champion` alias

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `No labelled rows in split 'train'` or file not found | Milestone 3 data missing | `python scripts\build_dataset.py` |
| `MemoryError` or the laptop freezes during training | Too little free RAM | Close other apps; or set `linear_max_features: 15000` in `configs\config.yaml` |
| Training is very slow | Random forest is the slowest model | Skip it: `python scripts\train_ml.py --models baseline_prior logreg_categorical logreg lightgbm` |
| `No model at ...relief_champion.joblib` | Training not run yet | Run step 3 |
| `mlflow` is not recognized | Venv not active | `.venv\Scripts\activate.bat`, or `python -m mlflow ui ...` |
| MLflow UI shows no runs | UI pointed at a different store | Start it from the project folder with exactly the command in step 6 |
| Port 5000 already in use | Another program uses it | Use `--port 5001` and open http://127.0.0.1:5001 |
| A second run creates "version 2" | Each training run registers a new version | Expected: the `champion` alias moves to the newest version |
