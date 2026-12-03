"""Run the monitoring checks over every time window and write the report.

Windows, oldest first:
* March and April 2026 - validation months (the review threshold was tuned here)
* May and June 2026   - test months (performance was measured here once)
* July 2026, by week  - the production stream the model has never seen

The reference for input drift is the training period; for score drift, the validation
period; for performance, the test period's PR-AUC stored with the model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eip.config import AppConfig  # noqa: E402
from eip.data.pipeline import load_split  # noqa: E402
from eip.ml.evaluate import GRID, INK, INK_2, SERIES, _style  # noqa: E402
from eip.ml.predict import load_bundle  # noqa: E402
from eip.monitoring.drift import (  # noqa: E402
    WindowResult,
    evaluate_window,
    mark_provisional,
    numeric_psi,
    recommendation,
    score_bins,
)

logger = logging.getLogger(__name__)


def score(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    return bundle["pipeline"].predict_proba(frame[bundle["input_columns"]])[:, 1]


def windows(cfg: AppConfig) -> list[tuple[str, str, pd.DataFrame]]:
    """(name, kind, rows) per window, oldest first."""
    out = []
    for split, kind in (("validation", "validation"), ("test", "test")):
        frame = load_split(cfg, split)
        for month, rows in frame.groupby(frame["date_received"].dt.to_period("M")):
            out.append((month.strftime("%b %Y"), kind, rows))
    prod = load_split(cfg, "prod_stream")
    week = prod["date_received"].dt.to_period("W-SUN")  # Monday-Sunday weeks
    for _, rows in prod.groupby(week):
        first, last = rows["date_received"].min(), rows["date_received"].max()
        out.append((f"{first:%b} {first.day}-{last.day}", "unseen", rows))
    return out


def daily_volume(rows: pd.DataFrame) -> float:
    days = (rows["date_received"].max() - rows["date_received"].min()).days + 1
    return len(rows) / max(days, 1)


def run_monitoring(cfg: AppConfig, bundle: dict | None = None) -> dict[str, Any]:
    mcfg = cfg.monitoring
    bundle = bundle or load_bundle()
    train = load_split(cfg, "train")
    reference_scores = score(bundle, load_split(cfg, "validation"))
    threshold = float(bundle["threshold"])
    baseline = bundle.get("test_metrics", {}).get("pr_auc")
    usual = daily_volume(load_split(cfg, "test"))  # complete months: the usual daily volume

    def check(name: str, rows: pd.DataFrame) -> WindowResult:
        return evaluate_window(
            name, rows, score(bundle, rows), train, reference_scores, threshold, baseline, mcfg
        )

    results: list[WindowResult] = []
    kinds: dict[str, str] = {}
    complete_unseen: list[pd.DataFrame] = []
    for name, kind, rows in windows(cfg):
        result = check(name, rows)
        mark_provisional(result, daily_volume(rows) / usual, mcfg.min_completeness)
        results.append(result)
        kinds[name] = kind
        if kind == "unseen" and not result.provisional:
            complete_unseen.append(rows)
        _log(result, kind)

    # The decision period: every complete week of the newest data together. Single weeks
    # are small, and provisional weeks are incomplete.
    if complete_unseen:
        rows = pd.concat(complete_unseen)
        first, last = rows["date_received"].min(), rows["date_received"].max()
        name = f"{first:%b} {first.day}-{last.day} (complete)"
        decision = check(name, rows)
        decision.completeness = round(daily_volume(rows) / usual, 3)
        results.append(decision)
        kinds[name] = "decision"
        _log(decision, "decision")
    else:
        decision = results[-1]

    return {
        "model": bundle["model_name"],
        "trained_at_utc": bundle.get("trained_at_utc"),
        "threshold": round(threshold, 4),
        "baseline_pr_auc": round(baseline, 4) if baseline else None,
        "config": mcfg.model_dump(),
        "windows": [{**asdict(r), "kind": kinds[r.name], "status": r.status} for r in results],
        "decision_window": decision.name,
        "reference_score_bins": score_bins(reference_scores, mcfg.psi_bins),
        "recommendation": recommendation([decision]),
    }


def _log(result: WindowResult, kind: str) -> None:
    pr = f"  PR-AUC {result.metrics['pr_auc']:.3f}" if result.metrics else ""
    logger.info(
        "%-22s %-10s rows %5d  volume %4.0f%%  %-11s score PSI %.3f%s",
        result.name,
        kind,
        result.rows,
        100 * result.completeness,
        result.status,
        result.score_psi,
        pr,
    )


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------
def _boundaries(ax, names: list[str], kinds: list[str]) -> None:
    """Shade the unseen windows; hatch the incomplete ones (labels ending in *)."""
    unseen = [i for i, k in enumerate(kinds) if k == "unseen"]
    if unseen:
        ax.axvspan(min(unseen) - 0.5, max(unseen) + 0.5, color=GRID, alpha=0.35, lw=0)
        ax.text(
            min(unseen) - 0.4,
            ax.get_ylim()[1],
            "unseen July data",
            va="top",
            fontsize=8,
            color=INK_2,
        )
    for i, name in enumerate(names):
        if name.endswith("*"):
            ax.axvspan(
                i - 0.5, i + 0.5, facecolor="none", edgecolor=INK_2, hatch="///", alpha=0.25, lw=0
            )


def _spread(values: list[float], gap: float) -> list[float]:
    """Label positions at least ``gap`` apart, as close as possible to ``values``."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = [0.0] * len(values)
    last = None
    for i in order:
        y = values[i] if last is None else max(values[i], last + gap)
        placed[i], last = y, y
    return placed


def _label(window: dict) -> str:
    """Tick label; provisional (incomplete) periods are marked with an asterisk."""
    return window["name"] + ("*" if window["status"] == "provisional" else "")


def plot_drift(report: dict, path: Path) -> Path:
    ws = [w for w in report["windows"] if w["kind"] != "decision"]
    names, kinds = [_label(w) for w in ws], [w["kind"] for w in ws]
    series = {f: [w["feature_psi"][f] for w in ws] for f in ws[0]["feature_psi"]}
    series["model score"] = [w["score_psi"] for w in ws]
    top = sorted(series, key=lambda f: max(series[f]), reverse=True)[:5]
    warn, alert = report["config"]["psi_warn"], report["config"]["psi_alert"]
    ymax = max(alert * 1.3, max(max(series[f]) for f in top) * 1.15)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(names))
    ax.set_ylim(0, ymax)
    label_y = _spread([series[f][-1] for f in top], gap=ymax * 0.045)
    for color, f, ly in zip(SERIES, top, label_y, strict=False):
        ax.plot(x, series[f], color=color, linewidth=2, marker="o", markersize=5, label=f)
        ax.text(x[-1] + 0.15, ly, f, va="center", fontsize=8, color=INK)
    for value, label in ((warn, "watch"), (alert, "act")):
        ax.axhline(value, color=INK_2, linewidth=1, linestyle="--")
        ax.text(-0.45, value, f" {label} ({value})", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(x, names, fontsize=8)
    ax.set_xlim(-0.6, len(names) - 0.4 + 1.2)
    ax.set_ylabel("PSI", color=INK_2, fontsize=9)
    _boundaries(ax, names, kinds)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=3)
    _style(
        ax,
        "Input and score drift by period",
        "PSI of the five most-shifted inputs vs training (score vs validation); "
        "hatched = incomplete period",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_performance(report: dict, path: Path) -> Path:
    ws = [w for w in report["windows"] if w["metrics"] and w["kind"] != "decision"]
    names, kinds = [_label(w) for w in ws], [w["kind"] for w in ws]
    x = np.arange(len(names))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    pr = [w["metrics"]["pr_auc"] for w in ws]
    base = [w["metrics"]["base_rate"] for w in ws]
    left.plot(x, pr, color=SERIES[0], linewidth=2, marker="o", markersize=5, label="PR-AUC")
    left.plot(x, base, color=INK_2, linewidth=1.5, linestyle=":", label="base rate (random)")
    if report["baseline_pr_auc"]:
        b = report["baseline_pr_auc"]
        left.axhline(
            b - report["config"]["pr_auc_drop_alert"],
            color=SERIES[1],
            linewidth=1,
            linestyle="--",
            label="alert level",
        )
    left.set_ylim(0, 1)
    left.set_xticks(x, names, fontsize=8, rotation=35, ha="right")
    _boundaries(left, names, kinds)
    left.legend(frameon=False, fontsize=8, loc="upper right")
    _style(left, "Ranking quality", "PR-AUC per period (higher is better)")

    observed = [100 * w["metrics"]["base_rate"] for w in ws]
    predicted = [100 * (w["metrics"]["base_rate"] - w["calibration_gap"]) for w in ws]
    right.plot(
        x,
        observed,
        color=SERIES[1],
        linewidth=2,
        marker="o",
        markersize=5,
        label="observed relief rate",
    )
    right.plot(
        x,
        predicted,
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=5,
        label="mean predicted probability",
    )
    right.set_ylim(0, max(observed + predicted) * 1.35)
    right.set_xticks(x, names, fontsize=8, rotation=35, ha="right")
    right.set_ylabel("%", color=INK_2, fontsize=9)
    _boundaries(right, names, kinds)
    right.legend(frameon=False, fontsize=8, loc="upper left")
    _style(right, "Calibration", "Observed vs predicted relief rate per period")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def write_monitoring_report(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "monitoring_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    plot_drift(report, out_dir / "drift_by_period.png")
    plot_performance(report, out_dir / "performance_by_period.png")
    c = report["config"]

    def pct(v):
        return "n/a" if v is None else f"{100 * v:.1f}%"

    lines = [
        "# Model monitoring report",
        "",
        f"Model `{report['model']}` (trained {str(report['trained_at_utc'])[:10]}), review "
        f"threshold {report['threshold']:.3f}, test-period PR-AUC {report['baseline_pr_auc']}.",
        "",
        f"**Recommendation:** {report['recommendation']}",
        "",
        "PSI: < {w} stable, {w}–{a} watch, > {a} act. Input drift is measured against the "
        "training period (Sep 2025–Feb 2026), score drift against validation, performance "
        "against the test period.".format(w=c["psi_warn"], a=c["psi_alert"]),
        "",
        "| Period | Data | Rows | Volume | Status | Max input PSI | Score PSI | Flagged | "
        "PR-AUC | Observed relief | Predicted | Alerts |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w in report["windows"]:
        m = w["metrics"] or {}
        top_feature = max(w["feature_psi"], key=w["feature_psi"].get)
        predicted = m.get("base_rate", 0) - (w["calibration_gap"] or 0) if m else None
        lines.append(
            f"| {w['name']} | {w['kind']} | {w['rows']:,} | {w['completeness']:.0%} | "
            f"{w['status']} | "
            f"{w['feature_psi'][top_feature]:.3f} ({top_feature}) | {w['score_psi']:.3f} | "
            f"{pct(w['flagged_share'])} | {m.get('pr_auc', float('nan')):.3f} | "
            f"{pct(m.get('base_rate'))} | {pct(predicted)} | "
            f"{sum(a['level'] != 'info' for a in w['alerts'])} |"
        )
    latest = report["windows"][-1]
    lines += [
        "",
        "*Volume* is rows per day relative to the complete test months. Periods marked "
        "*provisional* (and with * in the charts) are incomplete in the source data; their "
        "alerts are informational. The last row combines every complete week of new data "
        "and is the one the recommendation is based on.",
        "",
        "![](drift_by_period.png)",
        "",
        "![](performance_by_period.png)",
        "",
        f"## Alerts for {latest['name']}",
        "",
    ]
    lines += [f"- **{a['level']}** ({a['check']}): {a['detail']}" for a in latest["alerts"]] or [
        "None."
    ]
    provisional = [w for w in report["windows"] if w["status"] == "provisional"]
    if provisional:
        lines += ["", "## Provisional periods (information only)", ""]
        for w in provisional:
            lines += [f"- **{w['name']}**: " + "; ".join(a["detail"] for a in w["alerts"])]
    lines += [
        "",
        "## Input PSI per feature",
        "",
        "| Period | " + " | ".join(latest["feature_psi"]) + " |",
        "| --- | " + " | ".join("---:" for _ in latest["feature_psi"]) + " |",
    ]
    for w in report["windows"]:
        lines.append(
            f"| {w['name']} | " + " | ".join(f"{v:.3f}" for v in w["feature_psi"].values()) + " |"
        )
    lines += [
        "",
        f"Outcomes reach CFPB data about {c['label_delay_days']} days after a complaint, so "
        "in production the performance rows fill in weeks after the drift rows.",
        "",
    ]
    live = report.get("live")
    if live:
        lines += ["## Live API traffic (logs/predictions.jsonl)", ""]
        if not live["records"]:
            lines += [
                "No predictions logged yet. Use the API or run "
                "`python scripts\\replay_stream.py` to send July complaints through it.",
                "",
            ]
        else:
            lines += [
                f"{live['records']:,} records from {live['first']} to {live['last']}: "
                + ", ".join(f"{k} {v:,}" for k, v in live["by_kind"].items())
                + ".",
                "",
            ]
            if "risk" in live:
                r = live["risk"]
                psi_text = (
                    "not computed (fewer than 500 scores)"
                    if r["score_psi"] is None
                    else f"{r['score_psi']:.3f}"
                )
                lines += [
                    f"- Relief scores: {r['n']:,}, mean {r['mean_probability']:.1%}, "
                    f"flagged {r['flagged_share']:.1%}, PSI vs validation {psi_text}"
                ]
            if "ask" in live:
                a = live["ask"]
                lines += [
                    f"- Questions: {a['n']:,}, refused {a['refused']:.0%}, without "
                    f"citation {a['unsupported']:.0%}, median LLM time "
                    f"{a['median_llm_seconds']} s"
                ]
            if "brief" in live:
                b = live["brief"]
                lines += [
                    f"- Case briefs: {b['n']:,}, with a weak citation "
                    f"{b['with_weak_citation']:.0%}, rules without citation "
                    f"{b['rules_uncited']:.0%}, unverified numbers "
                    f"{b['with_unverified_number']:.0%}"
                ]
            lines += [
                f"- **{a['level']}** ({a['check']}): {a['detail']}" for a in live["alerts"]
            ] or ["- No live alerts."]
            lines += [""]
    path = out_dir / "monitoring_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def score_psi_of_log(scores: list[float], reference_scores: np.ndarray, bins: int) -> float:
    return round(numeric_psi(pd.Series(reference_scores), pd.Series(scores), bins), 4)
