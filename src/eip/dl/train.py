"""Train the PyTorch relief-risk model with the same protocol as Milestone 4.

Same splits, same target, same metric (validation PR-AUC), same threshold rule, same
test metrics, so the comparison with the Milestone 4 models is like for like.

Training details:
* Mini-batch AdamW on binary cross-entropy (``BCEWithLogitsLoss``).
* After every epoch: validation PR-AUC. The best epoch is checkpointed; training stops
  when validation has not improved for ``early_stopping_patience`` epochs.
* A "last" checkpoint (model + optimizer + history) is written every epoch, so a stopped
  run continues with ``--resume`` instead of starting over.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from torch import nn  # noqa: E402

from eip.config import AppConfig, Settings  # noqa: E402
from eip.dl.dataset import DLInputs, DLPreprocessor, make_batch  # noqa: E402
from eip.dl.model import ReliefNet  # noqa: E402
from eip.ml.evaluate import choose_threshold, compute_metrics  # noqa: E402
from eip.ml.predict import models_dir  # noqa: E402
from eip.ml.train import data_fingerprint, load_modelling_data  # noqa: E402

logger = logging.getLogger(__name__)

INK, INK_2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_scores(model: nn.Module, inputs: DLInputs, batch_size: int = 2048) -> np.ndarray:
    """Relief probabilities for every row, in order (evaluation mode, no gradients)."""
    model.eval()
    out = []
    for begin in range(0, len(inputs), batch_size):
        idx = np.arange(begin, min(begin + batch_size, len(inputs)))
        out.append(torch.sigmoid(model(make_batch(inputs, idx))).numpy())
    return np.concatenate(out)


def run_dir(cfg: AppConfig) -> Path:
    return cfg.paths.artifacts_dir / "dl" / cfg.dl.text_encoder


def _model_config(cfg: AppConfig, pre: DLPreprocessor, n_numeric: int, sentence_dim: int):
    return {
        "vocab_size": pre.vocab_size,
        "text_dim": cfg.dl.text_embedding_dim,
        "category_cardinalities": pre.category_cardinalities,
        "category_max_dim": cfg.dl.category_max_embedding_dim,
        "n_numeric": n_numeric,
        "hidden_sizes": list(cfg.dl.hidden_sizes),
        "dropout": cfg.dl.dropout,
        "sentence_dim": sentence_dim,
    }


def build_inputs(cfg: AppConfig, data: dict) -> tuple[DLPreprocessor, dict[str, DLInputs]]:
    """Fit the preprocessor on train and transform all three splits."""
    train_df = data["train"][0]
    pre = DLPreprocessor(cfg.dl, cfg.ml).fit(train_df)
    inputs = {}
    for split, (frame, _) in data.items():
        sentence = None
        if cfg.dl.text_encoder == "minilm":
            from eip.embeddings.encoder import embed_narratives

            sentence = embed_narratives(cfg, frame)
        inputs[split] = pre.transform(frame, sentence)
    return pre, inputs


def fit_model(
    cfg: AppConfig,
    model: ReliefNet,
    train: tuple[DLInputs, np.ndarray],
    val: tuple[DLInputs, np.ndarray],
    out_dir: Path,
    resume: bool = False,
    on_epoch=None,
) -> tuple[list[dict[str, float]], int]:
    """Train with early stopping. Returns (history, best_epoch); best weights are loaded."""
    dl = cfg.dl
    seed = cfg.data.random_seed
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out_dir / "checkpoint_best.pt", out_dir / "checkpoint_last.pt"
    (x_tr, y_tr), (x_va, y_va) = train, val
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=dl.learning_rate, weight_decay=dl.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    y_va_t = torch.from_numpy(y_va.astype(np.float32))

    history: list[dict[str, float]] = []
    start_epoch, best_score, best_epoch, stale = 0, -np.inf, -1, 0
    if resume and last_path.is_file():
        state = torch.load(last_path, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_score = state["history"], state["best_score"]
        best_epoch, stale = state["best_epoch"], state["stale"]
        start_epoch = state["epoch"] + 1
        logger.info(
            "Resumed after epoch %d (best val PR-AUC %.4f at epoch %d)",
            state["epoch"] + 1,
            best_score,
            best_epoch + 1,
        )

    for epoch in range(start_epoch, dl.max_epochs):
        if stale >= dl.early_stopping_patience:
            break
        started = time.perf_counter()
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(x_tr))  # resumable shuffle
        total, seen = 0.0, 0
        for begin in range(0, len(order), dl.batch_size):
            idx = order[begin : begin + dl.batch_size]
            if len(idx) < 2:  # BatchNorm needs at least two rows
                continue
            optimizer.zero_grad()
            loss = loss_fn(model(make_batch(x_tr, idx)), y_tr_t[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            seen += len(idx)

        val_scores = predict_scores(model, x_va)
        val_loss = float(
            loss_fn(torch.logit(torch.from_numpy(val_scores).clamp(1e-6, 1 - 1e-6)), y_va_t)
        )
        val_pr_auc = float(average_precision_score(y_va, val_scores))
        record = {
            "epoch": epoch + 1,
            "train_loss": round(total / max(seen, 1), 5),
            "val_loss": round(val_loss, 5),
            "val_pr_auc": round(val_pr_auc, 5),
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(record)
        if val_pr_auc > best_score:
            best_score, best_epoch, stale = val_pr_auc, epoch, 0
            torch.save(model.state_dict(), best_path)
        else:
            stale += 1
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "history": history,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "stale": stale,
            },
            last_path,
        )
        logger.info(
            "epoch %2d  train loss %.4f  val loss %.4f  val PR-AUC %.4f%s  (%.0fs)",
            epoch + 1,
            record["train_loss"],
            val_loss,
            val_pr_auc,
            "  *best*" if stale == 0 else "",
            record["seconds"],
        )
        if on_epoch:
            on_epoch(record)

    model.load_state_dict(torch.load(best_path, weights_only=True))
    return history, best_epoch


def plot_history(history: list[dict[str, float]], best_epoch: int, title: str, path: Path):
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    ax1.plot(
        epochs,
        [h["train_loss"] for h in history],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=4,
        label="train loss",
    )
    ax1.plot(
        epochs,
        [h["val_loss"] for h in history],
        color=ORANGE,
        linewidth=2,
        marker="o",
        markersize=4,
        label="validation loss",
    )
    ax1.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax1.set_ylabel("Binary cross-entropy", fontsize=9, color=INK_2)
    ax2.plot(
        epochs,
        [h["val_pr_auc"] for h in history],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=4,
    )
    ax2.axvline(best_epoch + 1, color=INK_2, linewidth=1, linestyle="--")
    ax2.text(
        best_epoch + 1.1,
        min(h["val_pr_auc"] for h in history),
        "best epoch",
        fontsize=8,
        color=INK_2,
    )
    ax2.set_ylabel("Validation PR-AUC", fontsize=9, color=INK_2)
    ax2.set_xlabel("Epoch", fontsize=9, color=INK_2)
    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8, length=0)
        ax.grid(color=GRID, linewidth=0.8)
    ax1.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _ml_reference(cfg: AppConfig) -> list[dict[str, Any]]:
    """Milestone 4 results to compare against (empty if M4 has not been run)."""
    path = cfg.paths.reports_dir / "ml" / "model_comparison.json"
    if not path.is_file():
        return []
    report = json.loads(path.read_text(encoding="utf-8"))
    return [m for m in report["models"] if m["name"] != "baseline_prior"]


def train_dl(cfg: AppConfig, settings: Settings, resume: bool = False) -> dict[str, Any]:
    """Full Milestone 5 run: train, evaluate, save bundle, log to MLflow, write report."""
    import mlflow

    from eip.tracking.mlflow_utils import setup_mlflow

    dl = cfg.dl
    seed = cfg.data.random_seed
    set_seed(seed)
    if dl.torch_threads:
        torch.set_num_threads(dl.torch_threads)
    name = f"pytorch_{dl.text_encoder}"
    out_dir = run_dir(cfg)

    data = load_modelling_data(cfg)
    started = time.perf_counter()
    pre, inputs = build_inputs(cfg, data)
    prep_seconds = time.perf_counter() - started
    sentence_dim = 0 if inputs["train"].sentence is None else inputs["train"].sentence.shape[1]
    model_config = _model_config(cfg, pre, inputs["train"].numeric.shape[1], sentence_dim)
    model = ReliefNet(**model_config)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("%s: %d parameters, inputs ready in %.0fs", name, n_params, prep_seconds)

    y = {split: data[split][1] for split in data}
    setup_mlflow(cfg, settings, cfg.ml.experiment_name)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"task": "relief_risk", "milestone": "5", "model": name})
        mlflow.log_params(
            {
                **{k: str(v) for k, v in model_config.items()},
                "parameters": n_params,
                "batch_size": dl.batch_size,
                "learning_rate": dl.learning_rate,
                "weight_decay": dl.weight_decay,
                "max_epochs": dl.max_epochs,
                "patience": dl.early_stopping_patience,
                "train_data_hash": data_fingerprint(data["train"][0]),
                "text_encoder": dl.text_encoder,
            }
        )

        def log_epoch(record: dict[str, float]) -> None:
            mlflow.log_metrics(
                {k: v for k, v in record.items() if k != "epoch"}, step=int(record["epoch"])
            )

        train_start = time.perf_counter()
        history, best_epoch = fit_model(
            cfg,
            model,
            (inputs["train"], y["train"]),
            (inputs["validation"], y["validation"]),
            out_dir,
            resume=resume,
            on_epoch=log_epoch,
        )
        train_seconds = time.perf_counter() - train_start

        s_va = predict_scores(model, inputs["validation"])
        s_te = predict_scores(model, inputs["test"])
        threshold = choose_threshold(y["validation"], s_va, cfg.ml.target_recall)
        val_metrics = compute_metrics(y["validation"], s_va, threshold)
        test_metrics = compute_metrics(y["test"], s_te, threshold)
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifact(str(out_dir / "checkpoint_best.pt"))

        bundle = {
            "kind": "pytorch",
            "model_name": name,
            "text_encoder": dl.text_encoder,
            "preprocessor": pre,
            "model_config": model_config,
            "state_dict": {k: v.clone() for k, v in model.state_dict().items()},
            "threshold": threshold,
            "best_epoch": best_epoch + 1,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "mlflow_run_id": run.info.run_id,
        }
        models_dir(cfg).mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, models_dir(cfg) / f"relief_{name}.joblib", compress=3)

        reports = cfg.paths.reports_dir / "dl"
        reports.mkdir(parents=True, exist_ok=True)
        curve = plot_history(
            history,
            best_epoch,
            f"{name}: training stops when validation stops improving",
            reports / f"training_curves_{dl.text_encoder}.png",
        )
        mlflow.log_artifact(str(curve))

    report = {
        "built_at_utc": bundle["trained_at_utc"],
        "model": name,
        "parameters": n_params,
        "model_config": model_config,
        "epochs_run": len(history),
        "best_epoch": best_epoch + 1,
        "prep_seconds": round(prep_seconds, 1),
        "train_seconds": round(train_seconds, 1),
        "threshold": threshold,
        "target_recall": cfg.ml.target_recall,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "ml_reference": [
            {
                "name": m["name"],
                "val_pr_auc": m["val_metrics"]["pr_auc"],
                "test_pr_auc": m["test_metrics"]["pr_auc"],
                "test_top20_capture": m["test_metrics"]["top20_capture"],
                "test_brier": m["test_metrics"]["brier"],
            }
            for m in _ml_reference(cfg)
        ],
    }
    write_dl_report(report, cfg.paths.reports_dir / "dl", dl.text_encoder)
    return report


def write_dl_report(report: dict[str, Any], out_dir: Path, encoder: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"dl_report_{encoder}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    v, t = report["val_metrics"], report["test_metrics"]
    rows = [
        f"| **{report['model']}** | {v['pr_auc']:.4f} | {t['pr_auc']:.4f} | "
        f"{t['top20_capture']:.1%} | {t['brier']:.4f} |"
    ] + [
        f"| {m['name']} (Milestone 4) | {m['val_pr_auc']:.4f} | {m['test_pr_auc']:.4f} | "
        f"{m['test_top20_capture']:.1%} | {m['test_brier']:.4f} |"
        for m in report["ml_reference"]
    ]
    lines = [
        f"# PyTorch relief-risk model ({encoder} text encoder)",
        "",
        f"Built {report['built_at_utc']} UTC by `scripts/train_dl.py`. "
        f"{report['parameters']:,} trainable parameters. Best epoch {report['best_epoch']} "
        f"of {report['epochs_run']} run (early stopping). Input preparation "
        f"{report['prep_seconds']:.0f}s, training {report['train_seconds']:.0f}s.",
        "",
        "## Comparison with Milestone 4 (same splits, same protocol)",
        "",
        "| Model | Validation PR-AUC | Test PR-AUC | Test top-20% capture | Test Brier |",
        "| --- | ---: | ---: | ---: | ---: |",
        *rows,
        "",
        f"Threshold {report['threshold']:.3f}, chosen on validation to catch "
        f"{report['target_recall']:.0%} of relief cases. On test it catches "
        f"{t['recall']:.1%} with precision {t['precision']:.3f}, flagging "
        f"{t['flagged_share']:.1%} of complaints.",
        "",
        "## Training history",
        "",
        "| Epoch | Train loss | Validation loss | Validation PR-AUC | Seconds |",
        "| ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {h['epoch']} | {h['train_loss']:.4f} | {h['val_loss']:.4f} | "
            f"{h['val_pr_auc']:.4f} | {h['seconds']:.0f} |"
            for h in report["history"]
        ],
        "",
        f"![](training_curves_{encoder}.png)",
        "",
    ]
    path = out_dir / f"dl_report_{encoder}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
