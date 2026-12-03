# Milestone 5 — Deep learning with PyTorch (Windows CMD)

## What we are building

A PyTorch network for the same relief-risk task as Milestone 4, trained and evaluated
under exactly the same protocol (same splits, validation-only choices, same threshold
rule, one look at test), so the two milestones can be compared like for like.

## Architecture and why

```text
narrative --TF-IDF weights--> EmbeddingBag (learned word vectors, 64-d) --\
product, sub-product, issue,                                              |
sub-issue, state, company -----> one learned embedding each (2-16-d) -----+--> concat
narrative statistics (6) -----> standardized ----------------------------/      |
[optional] frozen MiniLM sentence embedding (384-d) ---------------------/       v
                                     Linear 256 -> BatchNorm -> ReLU -> Dropout 0.3
                                     Linear  64 -> BatchNorm -> ReLU -> Dropout 0.3
                                     Linear   1 -> logit (relief probability via sigmoid)
```

- **Text as a TF-IDF-weighted bag of learned word embeddings** (`nn.EmbeddingBag`). It
  uses the same 30,000-term vocabulary as the logistic regression, so the comparison
  isolates what a learned dense representation plus a non-linear network adds. It trains
  in minutes on a CPU.
- **Category embeddings** let similar companies or issues share information, which
  one-hot encoding cannot.
- **Two hidden layers with BatchNorm and dropout:** enough capacity for interactions
  (this company with this issue) while staying regularized on 60,000 training rows.
- **Training:** AdamW on binary cross-entropy, batches of 512, early stopping on
  validation PR-AUC (patience 3). The best epoch is checkpointed, and a "last"
  checkpoint (model, optimizer, history) is written every epoch so `--resume`
  continues a stopped run.

**Why not fine-tune a transformer?** It was measured. Just *encoding* the 127,000
labelled narratives with the small all-MiniLM-L6-v2 model, with no training, ran at
59 narratives/s at 128 tokens and 26/s at 256 tokens on the 2-core test machine (about
36 and 80 minutes). Fine-tuning would multiply that by the number of epochs. The
optional `minilm` variant adds frozen MiniLM embeddings, computed once and cached, to
measure what a pretrained encoder adds.

## Results (measured; your run should match)

Same splits and protocol as Milestone 4 (after its company-coverage fix).

| Model | Validation PR-AUC | Test PR-AUC | Test top-20% capture | Test Brier | Training time |
| --- | ---: | ---: | ---: | ---: | --- |
| `pytorch_learned` (default) | 0.510 | 0.466 | 45.7% | 0.139 | about 1.5 min |
| `pytorch_minilm` (optional) | 0.516 | 0.473 | 47.5% | 0.134 | about 1.5 min + a one-time encoding of about 36 min |
| logreg, categories only (M4) | 0.520 | 0.480 | 47.0% | 0.130 | seconds |
| **logreg (M4 champion)** | **0.545** | **0.502** | **49.4%** | **0.127** | about 2.5 min |
| lightgbm (M4) | 0.541 | 0.497 | 48.1% | 0.135 | about 9 min |

What the numbers say:

- **The neural network does not beat the linear model here**, and that is a real result,
  not a failure. With 60,000 training rows, sparse text and many one-hot companies, a
  well-regularized logistic regression is very hard to beat. The network learns 2 million
  parameters, most of them in the 30,000 × 64 word-embedding table.
- **It overfits within a few epochs.** Validation loss is lowest at epoch 3 and rises
  afterwards while training loss keeps falling (see the training curves). Early stopping
  on validation PR-AUC keeps epoch 5 (learned) or epoch 4 (MiniLM). The late epochs also
  make it over-confident, which shows in its worse Brier score.
- **Stronger regularization did not change that.** A check on validation (weight decay
  0.01 instead of 0.0001, dropout 0.5 instead of 0.3) moved validation PR-AUC from 0.5101 to
  0.5112. Two of the planned five settings were run; the search was stopped there
  because the difference was negligible.
- **Pretrained sentence embeddings help a little.** Frozen MiniLM adds about 0.006 test
  PR-AUC over the learned embeddings, at the cost of a long one-time encoding on a CPU.
- **Interview takeaway:** choose the model by measurement. For this data the linear model
  is more accurate, better calibrated, faster and easier to explain. The network would
  likely gain from far more data or from fine-tuning a transformer on a GPU.

## Milestone 4 update: company coverage

Building this milestone exposed a confound. The first PyTorch run seemed to beat
LightGBM (0.466 vs 0.442 test PR-AUC), but the PyTorch preprocessing kept every company
with at least 20 training complaints (292), while Milestone 4 one-hot encoded only the top
50. Giving logistic regression the same 292 companies:

| Logistic regression | Validation PR-AUC | Test PR-AUC |
| --- | ---: | ---: |
| Top 50 companies (original M4) | 0.462 | 0.443 |
| All 292 companies with at least 20 training complaints | 0.545 | 0.501 |

The gain came from company coverage, not from deep learning. One setting,
`ml.top_company_count`, now controls company coverage for both milestones; its default is
`null` (no cap, minimum 20 training complaints). Milestone 4 was retrained, and its
champion changed from LightGBM to logistic regression (see `docs/milestone_04_ml.md`).

## Files in this milestone

| File | Purpose |
| --- | --- |
| `src/eip/embeddings/encoder.py` | MiniLM encoder with a resumable on-disk cache keyed by narrative hash |
| `src/eip/dl/dataset.py` | `DLPreprocessor` (fitted on train only) and batching for `EmbeddingBag` |
| `src/eip/dl/model.py` | `ReliefNet`, the network above |
| `src/eip/dl/train.py` | Training loop, early stopping, checkpoints and resume, evaluation, MLflow, report |
| `src/eip/dl/predict.py` | Load a saved PyTorch bundle and score complaint records |
| `scripts/train_dl.py` | Command: train and compare with Milestone 4 |
| `configs/config.yaml` | New `dl:` section; `ml.top_company_count` is now `null` (all companies with at least 20 training complaints) |
| `tests/unit/test_dl.py`, `tests/unit/test_embeddings_cache.py`, `tests/integration/test_train_dl.py` | 10 new tests |

## Steps

In the VS Code terminal with `(.venv)` active. Each line is a separate command.

### 1. Copy in the new files

Unzip the Milestone 5 zip over `C:\p1\enterprise-intelligence-platform`, choose
**Replace**, then:

```bat
pip install -e . --no-deps
pytest -m "not smoke"
```

Expected: `82 passed, 23 deselected`.

### 2. Retrain Milestone 4 with the new company setting

Needed once, because the comparison reads `reports\ml\model_comparison.json`. This takes
about 40 minutes on your laptop, so close the browser first:

```bat
python scripts\train_ml.py
```

Expected final lines:

```text
model                val PR-AUC test PR-AUC test top20
baseline_prior           0.1653     0.1909      19.5%
logreg_categorical       0.5204     0.4800      47.0%
logreg                   0.5451     0.5016      49.4%
random_forest            0.5045     0.4681      46.0%
lightgbm                 0.5406     0.4965      48.1%
Champion: logreg (registered version 2)
```

MLflow registers this as version 2 of `relief-classifier` and moves the `champion` alias
to it. Version 1 stays in the registry as history.

### 3. Train the PyTorch model

```bat
python scripts\train_dl.py
```

On the test machine this took 87 seconds (about 60 s to prepare inputs, then 2–3 s per epoch). Each epoch prints one line. `*best*` marks a new best validation PR-AUC.
Training stops 3 epochs after the last `*best*`. Expected final lines:

```text
epoch  1  train loss 0.4578  val loss 0.3800  val PR-AUC 0.4097  *best*
...
epoch  5  train loss 0.2624  val loss 0.3844  val PR-AUC 0.5101  *best*
epoch  6  train loss 0.2258  val loss 0.4222  val PR-AUC 0.4985
epoch  7  train loss 0.1863  val loss 0.4695  val PR-AUC 0.4913
epoch  8  train loss 0.1480  val loss 0.5726  val PR-AUC 0.4740
model                  val PR-AUC test PR-AUC test top20
pytorch_learned            0.5101      0.4661      45.7%
logreg_categorical         0.5204      0.4800      47.0%
logreg                     0.5451      0.5016      49.4%
random_forest              0.5045      0.4681      46.0%
lightgbm                   0.5406      0.4965      48.1%
Best epoch 5 of 8
```

If it is interrupted, continue with `python scripts\train_dl.py --resume`.

### 4. (Optional) The MiniLM variant

```bat
python scripts\train_dl.py --encoder minilm
```

The first run downloads the model (about 90 MB) and encodes about 127,000 narratives
once. On the 2-core test machine that took about 36 (measured at 59 narratives/s; 111 MB of cache) minutes; it may take longer
on yours. Progress and the estimated time left are printed every 4,096 narratives. If
you stop it, the next run continues where it left off; the cache is in
`artifacts\embeddings\`. Later runs reuse the cache and take minutes.

### 5. Read the report

Open `reports\dl\dl_report_learned.md` and press **Ctrl+Shift+V**: the comparison table,
the epoch-by-epoch history, and the training curves.

### 6. Commit

```bat
git add .
git commit -m "Milestone 5: PyTorch model; Milestone 4 company coverage fix"
```

## Validation checklist

- [ ] `pytest -m "not smoke"` shows 82 passed
- [ ] `train_ml.py` shows the new Milestone 4 table and registers version 2
- [ ] `train_dl.py` stops early and its report matches the table above
- [ ] `artifacts\dl\learned\` has `checkpoint_best.pt` and `checkpoint_last.pt`

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| The comparison table in the DL report is empty | Milestone 4 not retrained yet | Run step 2 first |
| `OSError: [WinError 126]` / `c10.dll` | Visual C++ runtime missing (torch) | Install `https://aka.ms/vs/17/release/vc_redist.x64.exe` and reopen VS Code |
| Training stopped (closed window, sleep) | Interrupted run | `python scripts\train_dl.py --resume` |
| Laptop is slow or unresponsive during training | PyTorch uses every core | Set `torch_threads: 2` under `dl:` in `configs\config.yaml` |
| MiniLM download fails | Network blocks huggingface.co | Use the default `learned` encoder; the MiniLM variant is optional |
| `You are sending unauthenticated requests to the HF Hub` | Informational warning | Ignore; no token is needed for this public model |
| Results differ slightly from the table | Floating-point differences between machines | Differences in the 3rd–4th decimal are expected |
