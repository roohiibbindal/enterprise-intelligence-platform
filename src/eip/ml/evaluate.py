"""Metrics, threshold selection and evaluation charts for the relief classifier."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Reference palette (dataviz skill), fixed categorical order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def choose_threshold(y_true: np.ndarray, scores: np.ndarray, target_recall: float) -> float:
    """Highest score threshold whose recall is still >= ``target_recall``.

    Call this on VALIDATION data only. Using the highest qualifying threshold flags as
    few complaints as possible while still catching the target share of relief cases.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # recall[i] is the recall when predicting positive for scores >= thresholds[i].
    ok = np.flatnonzero(recall[:-1] >= target_recall)
    if ok.size == 0:
        return float(thresholds.min())
    return float(thresholds[ok.max()])


def top_share_capture(y_true: np.ndarray, scores: np.ndarray, share: float = 0.2) -> float:
    """Share of all relief cases found in the top ``share`` of complaints by score.

    The triage view: if reviewers can read only 20% of complaints, how many of the
    relief cases does the ranking put in front of them? Random ranking gives ``share``.
    """
    n_top = max(1, int(round(len(scores) * share)))
    top = np.argsort(-scores, kind="stable")[:n_top]
    total = y_true.sum()
    return float(y_true[top].sum() / total) if total else float("nan")


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """All reported metrics for one model on one split."""
    y_true = np.asarray(y_true).astype(int)
    pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "flagged_share": float(pred.mean()),
        "top20_capture": top_share_capture(y_true, scores, 0.2),
        "base_rate": float(y_true.mean()),
        "threshold": float(threshold),
    }


def calibration_gap_by_group(
    groups: pd.Series, y_true: np.ndarray, scores: np.ndarray, min_rows: int = 100
) -> pd.DataFrame:
    """Predicted vs observed relief rate per group, largest absolute gap first.

    On the test split this exposes concept drift: a group (e.g. a company) whose
    behaviour changed after the training months shows a large gap.
    """
    frame = pd.DataFrame({"group": groups.to_numpy(), "y": y_true, "p": scores})
    table = frame.groupby("group").agg(
        rows=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")
    )
    table = table.loc[table["rows"] >= min_rows]
    table["gap"] = table["observed"] - table["predicted"]
    return table.reindex(table["gap"].abs().sort_values(ascending=False).index).round(3)


def _style(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], base_rate: float, path: Path
) -> Path:
    """Precision-recall curves on the test split, one line per model."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for color, (name, (y, s)) in zip(SERIES, curves.items(), strict=False):
        precision, recall, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        ax.plot(recall, precision, color=color, linewidth=2, label=f"{name} (PR-AUC {ap:.3f})")
    ax.axhline(base_rate, color=INK_2, linewidth=1, linestyle="--")
    ax.text(
        0.01,
        base_rate - 0.035,
        f"random ranking ({base_rate:.1%})",
        ha="left",
        fontsize=8,
        color=INK_2,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall (share of relief cases caught)", fontsize=9, color=INK_2)
    ax.set_ylabel("Precision (share of flags that are relief)", fontsize=9, color=INK_2)
    best = max(curves, key=lambda n: average_precision_score(*curves[n]))
    _style(
        ax,
        f"{best} ranks relief cases best on the test months",
        "Precision-recall curves, test split (May-Jun 2026)",
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_calibration(y: np.ndarray, scores: np.ndarray, name: str, path: Path) -> Path:
    """Reliability curve: predicted probability vs observed relief rate (test split)."""
    observed, predicted = calibration_curve(y, scores, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle="--")
    ax.text(0.62, 0.56, "perfect calibration", fontsize=8, color=INK_2, rotation=38)
    ax.plot(predicted, observed, color=SERIES[0], linewidth=2, marker="o", markersize=5)
    top = float(max(predicted.max(), observed.max())) * 1.1
    ax.set_xlim(0, min(1, top))
    ax.set_ylim(0, min(1, top))
    ax.set_xlabel("Mean predicted probability (10 equal-size bins)", fontsize=9, color=INK_2)
    ax.set_ylabel("Observed relief rate", fontsize=9, color=INK_2)
    _style(ax, f"Calibration of {name}", "Test split; points on the dashed line are calibrated")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
