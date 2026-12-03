"""Summary of what the API served, from logs/predictions.jsonl (no complaint text).

Answers: how much traffic, do live relief scores still look like the validation period,
how often the assistant refuses or answers without citations, and how often case briefs
trip their automatic checks.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

import numpy as np

from eip.config import MonitoringConfig
from eip.monitoring.drift import level, psi_against_bins

# Sampling noise alone gives a PSI of about (bins - 1) / n: 0.09 for 100 scores (a false
# "watch"), 0.02 for 500. Below this many scores the live PSI is not reported.
MIN_ROWS_FOR_PSI = 500


def _rate(rows: list[dict], key: str) -> float | None:
    return round(sum(bool(r.get(key)) for r in rows) / len(rows), 3) if rows else None


def summarize_log(
    records: list[dict[str, Any]], reference_bins: dict | None, cfg: MonitoringConfig
) -> dict[str, Any]:
    by_kind: dict[str, list[dict]] = {}
    for r in records:
        by_kind.setdefault(r.get("kind", "unknown"), []).append(r)
    out: dict[str, Any] = {
        "records": len(records),
        "first": records[0]["ts"] if records else None,
        "last": records[-1]["ts"] if records else None,
        "by_kind": {k: len(v) for k, v in sorted(by_kind.items())},
        "alerts": [],
    }

    risk = by_kind.get("risk", [])
    if risk:
        scores = np.array([r["probability"] for r in risk], dtype=float)
        out["risk"] = {
            "n": len(risk),
            "mean_probability": round(float(scores.mean()), 4),
            "flagged_share": _rate(risk, "flagged"),
            "models": dict(Counter(r.get("model") for r in risk)),
            "top_products": dict(Counter(r.get("product") for r in risk).most_common(5)),
            "score_psi": None,
        }
        if reference_bins and len(risk) >= MIN_ROWS_FOR_PSI:
            value = round(psi_against_bins(reference_bins, scores), 4)
            out["risk"]["score_psi"] = value
            lv = level(value, cfg.psi_warn, cfg.psi_alert)
            if lv != "ok":
                out["alerts"].append(
                    {
                        "level": lv,
                        "check": "live score drift",
                        "detail": f"score PSI {value:.3f} vs validation",
                    }
                )

    asks = by_kind.get("ask", [])
    if asks:
        seconds = [r["llm_seconds"] for r in asks if r.get("llm_seconds")]
        out["ask"] = {
            "n": len(asks),
            "refused": _rate(asks, "refused"),
            "unsupported": _rate(asks, "unsupported"),
            "median_llm_seconds": round(statistics.median(seconds), 1) if seconds else None,
        }
        if out["ask"]["unsupported"] and out["ask"]["unsupported"] > 0.05:
            out["alerts"].append(
                {
                    "level": "warn",
                    "check": "answers without citations",
                    "detail": f"{out['ask']['unsupported']:.0%} of answers",
                }
            )

    briefs = by_kind.get("brief", [])
    if briefs:
        out["brief"] = {
            "n": len(briefs),
            "with_weak_citation": round(
                sum(r.get("weak_citations", 0) > 0 for r in briefs) / len(briefs), 3
            ),
            "rules_uncited": _rate(briefs, "rules_uncited"),
            "with_unverified_number": round(
                sum(r.get("unverified_numbers", 0) > 0 for r in briefs) / len(briefs), 3
            ),
        }

    routes = by_kind.get("route", [])
    if routes:
        out["route"] = {
            "n": len(routes),
            "top_products": dict(Counter(r.get("top") for r in routes).most_common(5)),
        }
    return out
