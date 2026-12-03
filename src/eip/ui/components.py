"""Pure helpers for the Streamlit app: charts and HTML that are easy to unit-test."""

from __future__ import annotations

import html

import altair as alt
import pandas as pd


def chart_height(rows: int, per_row: int = 34, extra: int = 90) -> int:
    """Pixel height for a horizontal bar chart: one row per bar plus axis and legend."""
    return rows * per_row + extra


# Diverging pair from the project's chart palette (validated for colour-blind readers):
# red raises the relief probability, blue lowers it. Direction is also written in text.
RAISES, LOWERS = "#ec4647", "#257de0"

ENTITY_COLOURS = {  # light backgrounds; text stays dark for contrast
    "MONEY": "#d9f0e3",
    "REGULATION": "#fde2cf",
    "ACCOUNT_TYPE": "#dbe9fb",
    "ORG": "#ece4f7",
}


def reasons_chart(reasons: list[dict]) -> alt.Chart:
    """Horizontal bars of SHAP contributions on one zero-centred axis, strongest first."""
    frame = pd.DataFrame(reasons)
    frame["effect"] = frame["contribution"].map(lambda v: "raises" if v > 0 else "lowers")
    order = frame.reindex(frame["contribution"].abs().sort_values(ascending=False).index)
    return (
        alt.Chart(order)
        .mark_bar(cornerRadiusEnd=4, size=14)
        .encode(
            x=alt.X(
                "contribution:Q",
                title="Effect on relief probability (log-odds)",
                axis=alt.Axis(grid=True, gridOpacity=0.3),
            ),
            y=alt.Y(
                "feature:N", sort=list(order["feature"]), title=None, axis=alt.Axis(labelLimit=320)
            ),
            color=alt.Color(
                "effect:N",
                title="Effect",
                scale=alt.Scale(domain=["raises", "lowers"], range=[RAISES, LOWERS]),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("contribution:Q", title="Contribution", format="+.3f"),
                alt.Tooltip("effect:N", title="Effect"),
            ],
        )
        .properties(height=chart_height(len(order), extra=0))
    )


def routing_chart(suggestions: list[dict]) -> alt.Chart:
    frame = pd.DataFrame(suggestions)
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, size=14, color=LOWERS)
        .encode(
            x=alt.X(
                "score:Q",
                title="Router confidence",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
            ),
            y=alt.Y("product:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            tooltip=[
                alt.Tooltip("product:N", title="Product"),
                alt.Tooltip("score:Q", title="Confidence", format=".0%"),
            ],
        )
        .properties(height=chart_height(len(frame), extra=0))
    )


def highlight_entities(text: str, entities: list[dict]) -> str:
    """HTML of ``text`` with entities marked. Everything is escaped (no HTML injection)."""
    parts, cursor = [], 0
    for e in sorted(entities, key=lambda e: e["start"]):
        start, end = e["start"], e["end"]
        if start < cursor or text[start:end] != e["text"]:
            continue  # overlapping or offsets that do not match: show the text plain
        parts.append(html.escape(text[cursor:start]))
        colour = ENTITY_COLOURS.get(e["label"], "#eeeeee")
        parts.append(
            f'<mark style="background:{colour};color:#1a1a1a;padding:1px 4px;'
            f'border-radius:4px">{html.escape(text[start:end])}'
            f'<sup style="font-size:0.65em;margin-left:3px">{html.escape(e["label"])}</sup></mark>'
        )
        cursor = end
    parts.append(html.escape(text[cursor:]))
    return "".join(parts)


def brief_checks(brief: dict) -> list[str]:
    """Plain-language warnings from the brief's automatic checks."""
    out = []
    if brief.get("rules_uncited"):
        out.append("The 'Relevant rules' section cites no passage, so its rules are unverified.")
    for w in brief.get("weak_citations", []):
        out.append(
            f"Sentence citing {w['cites']} shares only {100 * w['overlap']:.0f}% of its "
            f"words with that passage: “{w['sentence'][:160]}”"
        )
    if brief.get("unverified_numbers"):
        out.append(
            "Numbers not found in the narrative, model outputs or passages: "
            + ", ".join(brief["unverified_numbers"])
        )
    if brief.get("invalid_citations"):
        out.append(f"Cites passages that do not exist: {brief['invalid_citations']}")
    return out
