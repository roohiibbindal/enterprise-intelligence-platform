"""Drift and performance monitoring for the relief-risk model.

Three questions, answered per time window (month, or week of the newest month):

1. **Input drift** (no labels needed): do the features still look like the training data?
   Population Stability Index (PSI) per feature against the training period.
2. **Score drift** (no labels needed): does the model's score distribution still look like
   the validation period, where the review threshold was chosen?
3. **Performance and calibration** (needs outcomes, which arrive weeks later): PR-AUC,
   recall at the threshold, and whether predicted relief rates still match observed ones,
   overall and per company (concept drift: a company changing how it responds).

Each window gets an alert level, and the report says which checks fired and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from eip.config import MonitoringConfig
from eip.ml.evaluate import calibration_gap_by_group, compute_metrics

_EPS = 1e-4  # stands in for an empty bin, so log(0) never happens

NUMERIC_FEATURES = ["word_count", "redaction_count"]
CATEGORICAL_FEATURES = ["product", "sub_product", "issue", "sub_issue", "company", "state"]
FLAG_FEATURES = ["tag_older_american", "tag_servicemember"]


def psi(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI between two distributions given as shares over the same bins."""
    ref = np.clip(np.asarray(reference, dtype=float), _EPS, None)
    cur = np.clip(np.asarray(current, dtype=float), _EPS, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def numeric_psi(reference: pd.Series, current: pd.Series, bins: int) -> float:
    """PSI on quantile bins of the reference (each holds ~1/bins of the reference)."""
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref, edges)[0] / len(ref)
    cur_share = np.histogram(cur, edges)[0] / max(len(cur), 1)
    return psi(ref_share, cur_share)


def score_bins(reference: np.ndarray, bins: int) -> dict[str, list[float]]:
    """Quantile bin edges and shares of reference scores, stored so live data can be
    compared later without re-scoring the reference period."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    inner = edges[1:-1]
    shares = np.histogram(reference, np.concatenate([[-np.inf], inner, [np.inf]]))[0]
    return {
        "inner_edges": [round(float(e), 6) for e in inner],
        "shares": [round(float(x), 6) for x in shares / len(reference)],
    }


def psi_against_bins(bins: dict[str, list[float]], current: np.ndarray) -> float:
    edges = np.concatenate([[-np.inf], bins["inner_edges"], [np.inf]])
    shares = np.histogram(np.asarray(current, dtype=float), edges)[0] / max(len(current), 1)
    return psi(np.asarray(bins["shares"]), shares)


def categorical_psi(reference: pd.Series, current: pd.Series, top: int) -> float:
    """PSI over the reference's ``top`` categories; everything else is "other"."""
    ref = reference.astype("string").fillna("missing")
    cur = current.astype("string").fillna("missing")
    keep = set(ref.value_counts().index[:top])
    ref = ref.where(ref.isin(keep), "other")
    cur = cur.where(cur.isin(keep), "other")
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    ref_share = ref.value_counts(normalize=True).reindex(cats, fill_value=0)
    cur_share = cur.value_counts(normalize=True).reindex(cats, fill_value=0)
    return psi(ref_share.to_numpy(), cur_share.to_numpy())


def feature_psi(
    reference: pd.DataFrame, current: pd.DataFrame, cfg: MonitoringConfig
) -> dict[str, float]:
    out = {}
    for col in NUMERIC_FEATURES:
        out[col] = numeric_psi(reference[col], current[col], cfg.psi_bins)
    for col in CATEGORICAL_FEATURES + FLAG_FEATURES:
        out[col] = categorical_psi(reference[col], current[col], cfg.top_categories)
    return {k: round(v, 4) for k, v in out.items()}


def level(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


@dataclass
class WindowResult:
    name: str
    start: str
    end: str
    rows: int
    labelled: int
    feature_psi: dict[str, float]
    score_psi: float
    mean_score: float
    flagged_share: float
    metrics: dict[str, float] | None  # None when the window has no outcomes yet
    calibration_gap: float | None  # observed - mean predicted relief rate
    company_gaps: list[dict[str, Any]] = field(default_factory=list)
    alerts: list[dict[str, str]] = field(default_factory=list)
    completeness: float = 1.0  # rows per day relative to the usual volume

    @property
    def provisional(self) -> bool:
        return any(a["check"] == "completeness" for a in self.alerts)

    @property
    def status(self) -> str:
        levels = {a["level"] for a in self.alerts}
        if "alert" in levels:
            return "alert"
        if "warn" in levels:
            return "warn"
        return "provisional" if "info" in levels else "ok"


def mark_provisional(result: WindowResult, completeness: float, minimum: float) -> None:
    """Downgrade alerts of an incomplete period to information (see min_completeness)."""
    result.completeness = round(completeness, 3)
    if completeness >= minimum:
        return
    for alert in result.alerts:
        alert["level"], alert["provisional"] = "info", "yes"
    result.alerts.insert(
        0,
        {
            "level": "info",
            "check": "completeness",
            "provisional": "yes",
            "detail": f"only {completeness:.0%} of the usual daily volume: the source has not "
            "published all complaints for these days yet (fast responders arrive first)",
        },
    )


def evaluate_window(
    name: str,
    window: pd.DataFrame,
    scores: np.ndarray,
    train: pd.DataFrame,
    reference_scores: np.ndarray,
    threshold: float,
    baseline_pr_auc: float | None,
    cfg: MonitoringConfig,
) -> WindowResult:
    """All checks for one window. ``scores`` are the model's scores for ``window``."""
    fpsi = feature_psi(train, window, cfg)
    spsi = round(numeric_psi(pd.Series(reference_scores), pd.Series(scores), cfg.psi_bins), 4)
    labelled = window["target_relief"].notna().to_numpy()
    result = WindowResult(
        name=name,
        start=str(window["date_received"].min().date()),
        end=str(window["date_received"].max().date()),
        rows=len(window),
        labelled=int(labelled.sum()),
        feature_psi=fpsi,
        score_psi=spsi,
        mean_score=round(float(scores.mean()), 4),
        flagged_share=round(float((scores >= threshold).mean()), 4),
        metrics=None,
        calibration_gap=None,
    )
    for feature, value in fpsi.items():
        lv = level(value, cfg.psi_warn, cfg.psi_alert)
        if lv != "ok":
            result.alerts.append(
                {"level": lv, "check": "input drift", "detail": f"{feature} PSI {value:.3f}"}
            )
    lv = level(spsi, cfg.psi_warn, cfg.psi_alert)
    if lv != "ok":
        result.alerts.append(
            {"level": lv, "check": "score drift", "detail": f"score PSI {spsi:.3f} vs validation"}
        )

    if labelled.sum() >= 100 and window.loc[labelled, "target_relief"].nunique() == 2:
        y = window.loc[labelled, "target_relief"].astype(int).to_numpy()
        s = scores[labelled]
        result.metrics = {k: round(v, 4) for k, v in compute_metrics(y, s, threshold).items()}
        result.calibration_gap = round(float(y.mean() - s.mean()), 4)
        if baseline_pr_auc is not None:
            drop = baseline_pr_auc - result.metrics["pr_auc"]
            if drop >= cfg.pr_auc_drop_alert:
                result.alerts.append(
                    {
                        "level": "alert",
                        "check": "performance",
                        "detail": f"PR-AUC {result.metrics['pr_auc']:.3f}, "
                        f"{drop:.3f} below the test period",
                    }
                )
        if abs(result.calibration_gap) >= cfg.calibration_gap_alert:
            result.alerts.append(
                {
                    "level": "warn",
                    "check": "calibration",
                    "detail": f"observed relief rate {y.mean():.1%} vs predicted {s.mean():.1%}",
                }
            )
        gaps = calibration_gap_by_group(
            window.loc[labelled, "company"], y, s, min_rows=cfg.company_min_rows
        )
        big = gaps.loc[gaps["gap"].abs() >= cfg.company_gap_alert]
        result.company_gaps = [
            {"company": str(c), **{k: float(v) for k, v in r.items()}}
            for c, r in big.head(10).iterrows()
        ]
        for row in result.company_gaps[:5]:
            result.alerts.append(
                {
                    "level": "warn",
                    "check": "company concept drift",
                    "detail": f"{row['company']}: observed {row['observed']:.0%}"
                    f" vs predicted {row['predicted']:.0%} ({int(row['rows'])} "
                    "complaints)",
                }
            )
    return result


def recommendation(results: list[WindowResult]) -> str:
    """Plain-language action from the newest window (and the trend)."""
    latest = results[-1]
    perf = [a for a in latest.alerts if a["check"] == "performance"]
    drift = [
        a
        for a in latest.alerts
        if a["check"] in ("input drift", "score drift") and a["level"] == "alert"
    ]
    companies = [a for a in latest.alerts if a["check"] == "company concept drift"]
    if perf:
        return (
            "Retrain: performance has dropped below the alert level. Retrain on the most "
            "recent labelled months and compare against the current champion before "
            "promoting."
        )
    if drift:
        return (
            "Investigate: inputs or scores shifted significantly. Check whether the "
            "change is real (new products, intake changes) before outcomes confirm an "
            "effect on accuracy."
        )
    if companies:
        return (
            "Watch: overall performance holds, but some companies' outcomes no longer "
            "match the model. Review those companies; retraining on recent months would "
            "absorb the change."
        )
    return "No action: inputs, scores and performance are within the configured limits."
