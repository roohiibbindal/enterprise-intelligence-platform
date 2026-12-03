"""Exploratory data analysis: computed tables first, charts drawn from those tables.

Every function that returns a number returns a DataFrame, so the notebook, the
Markdown summary and the tests all use the same calculations.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed (works headless and in Docker)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from eip.config import AppConfig  # noqa: E402
from eip.data.clean import map_relief_target  # noqa: E402
from eip.data.ingest import load_interim  # noqa: E402
from eip.data.pipeline import load_split  # noqa: E402
from eip.data.schema import SPLIT_NAMES  # noqa: E402

logger = logging.getLogger(__name__)

# Reference palette (dataviz skill): fixed categorical order, recessive greys for axes.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
CREDIT_REPORTING = "Credit reporting or other personal consumer reports"


# ---------------------------------------------------------------------------- tables
def monthly_scope_table(interim: pd.DataFrame) -> pd.DataFrame:
    """Narrative rows per month, split into credit reporting vs every other product."""
    month = interim["date_received"].str[:7]
    is_cr = interim["product"].eq(CREDIT_REPORTING)
    table = (
        pd.DataFrame({"month": month, "credit_reporting": is_cr, "other": ~is_cr})
        .groupby("month")[["credit_reporting", "other"]]
        .sum()
    )
    table["credit_reporting_share"] = (table["credit_reporting"] / table.sum(axis=1)).round(3)
    return table


def relief_by_month(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Relief rate and row count per month across all processed splits."""
    rows = []
    for name, frame in splits.items():
        g = frame.groupby("month")["target_relief"]
        part = pd.DataFrame({"relief_rate": g.mean(), "rows": g.size(), "split": name})
        rows.append(part)
    out = pd.concat(rows).sort_index()
    out["relief_rate"] = out["relief_rate"].astype(float).round(4)
    return out


def relief_by_product(train: pd.DataFrame) -> pd.DataFrame:
    """Relief rate per product on the training split, highest first."""
    g = train.groupby("product")["target_relief"]
    out = pd.DataFrame({"relief_rate": g.mean().astype(float).round(4), "rows": g.count()})
    return out.sort_values("relief_rate", ascending=False)


def word_count_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Narrative length percentiles per split (words)."""
    q = [0.1, 0.5, 0.9, 0.99]
    out = pd.DataFrame(
        {name: frame["word_count"].quantile(q).round(0) for name, frame in splits.items()}
    ).T
    out.columns = [f"p{int(x * 100)}" for x in q]
    out["max"] = [int(f["word_count"].max()) for f in splits.values()]
    return out.astype(int)


def leakage_table(interim: pd.DataFrame, column: str) -> pd.DataFrame:
    """Relief rate by the values of a post-outcome column (shows why it is excluded)."""
    scoped = interim.loc[~interim["product"].eq(CREDIT_REPORTING)]
    target = map_relief_target(scoped["company_response"].astype("string"))
    values = scoped[column].replace("", "(empty)")
    g = pd.DataFrame({"value": values, "y": target}).dropna().groupby("value")["y"]
    out = pd.DataFrame({"relief_rate": g.mean().astype(float).round(3), "rows": g.size()})
    return out.sort_values("rows", ascending=False)


def to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table (avoids an extra dependency on tabulate)."""
    index_name = df.index.name or ""
    header = [index_name, *map(str, df.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx), *map(str, row.tolist())]) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- charts
def _style(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK_2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_scope_break(table: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = range(len(table))
    ax.bar(x, table["other"], color=BLUE, width=0.7, label="All other products")
    ax.bar(
        x,
        table["credit_reporting"],
        bottom=table["other"],
        color=ORANGE,
        width=0.7,
        edgecolor="white",
        linewidth=2,
        label="Credit reporting",
    )
    ax.set_xticks(list(x), table.index, rotation=0, fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    _style(
        ax,
        "Credit-reporting narratives almost disappear after December 2025",
        "Narrative rows per month in the CFPB archive, before cleaning",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_relief_by_month(table: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    months = list(table.index)
    x = range(len(months))
    ax.plot(x, table["relief_rate"] * 100, color=BLUE, linewidth=2, marker="o", markersize=5)
    # Shade alternate splits and name each one at the top of the plot.
    for i, name in enumerate(SPLIT_NAMES):
        idx = [k for k, m in enumerate(months) if table.iloc[k]["split"] == name]
        if not idx:
            continue
        if i % 2 == 1:
            ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color="#f3f3f3", zorder=0)
        ax.text((idx[0] + idx[-1]) / 2, 1.0, name, ha="center", fontsize=9, color=INK_2)
    ax.set_ylim(0, 26)
    lo, hi = table["relief_rate"].min(), table["relief_rate"].max()
    ax.set_xticks(list(x), months, fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    _style(
        ax,
        f"Monthly relief rate stays between {lo:.0%} and {hi:.0%} after the scope filter",
        "Share of labelled complaints closed with monetary or non-monetary relief, by month",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_relief_by_product(table: pd.DataFrame, path: Path) -> Path:
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(t.index, t["relief_rate"] * 100, color=BLUE, height=0.65)
    for y, v in enumerate(t["relief_rate"] * 100):
        ax.text(v + 0.4, y, f"{v:.1f}%", va="center", fontsize=8, color=INK_2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    lo, hi = table["relief_rate"].min(), table["relief_rate"].max()
    _style(
        ax,
        f"Relief rates range from {lo:.0%} to {hi:.0%} across products",
        "Relief rate by product, training split",
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(axis="y", labelsize=8, colors=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_word_counts(train: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    bins = [2**k for k in range(2, 14)]
    ax.hist(train["word_count"], bins=bins, color=BLUE, edgecolor="white", linewidth=2)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Words per narrative (log scale)", fontsize=9, color=INK_2)
    median = int(train["word_count"].median())
    ax.axvline(median, color=INK, linewidth=1, linestyle="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.text(median * 1.08, ax.get_ylim()[1] * 0.95, f"median {median}", fontsize=8, color=INK)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    p10, p90 = (int(train["word_count"].quantile(q)) for q in (0.1, 0.9))
    _style(
        ax,
        f"80% of narratives run {p10} to {p90} words",
        "Narrative length, training split (number of narratives per length band)",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------- runner
def run_eda(cfg: AppConfig) -> Path:
    """Compute every table, draw every chart, write ``reports/eda/eda_summary.md``."""
    out = cfg.paths.reports_dir / "eda"
    out.mkdir(parents=True, exist_ok=True)

    interim = load_interim(
        cfg,
        columns=[
            "date_received",
            "product",
            "company_response",
            "timely_response",
            "company_public_response",
        ],
    )
    cols = ["month", "product", "target_relief", "word_count"]
    splits = {name: load_split(cfg, name, columns=cols) for name in SPLIT_NAMES}

    scope = monthly_scope_table(interim)
    by_month = relief_by_month(splits)
    by_product = relief_by_product(splits["train"])
    lengths = word_count_table(splits)
    timely = leakage_table(interim, "timely_response")
    public = leakage_table(interim, "company_public_response").head(6)

    plot_scope_break(scope, out / "01_scope_break.png")
    plot_relief_by_month(by_month, out / "02_relief_by_month.png")
    plot_relief_by_product(by_product, out / "03_relief_by_product.png")
    plot_word_counts(splits["train"], out / "04_word_counts.png")

    md = to_markdown_table

    text = "\n\n".join(
        [
            "# Exploratory data analysis",
            "All numbers are computed by `scripts/eda_report.py` from the interim and "
            "processed data.",
            "## 1. Scope: credit reporting vs other products (narrative rows, before cleaning)",
            "![](01_scope_break.png)",
            md(scope),
            "## 2. Relief rate by month",
            "![](02_relief_by_month.png)",
            md(by_month),
            "## 3. Relief rate by product (train)",
            "![](03_relief_by_product.png)",
            md(by_product),
            "## 4. Narrative length (words)",
            "![](04_word_counts.png)",
            md(lengths),
            "## 5. Why post-outcome columns are excluded",
            "These columns are recorded after the company responds, so they do not exist "
            "when a new complaint arrives and cannot be model inputs. Some of their values "
            "are also associated with the outcome, as the relief rates below show.",
            "### Timely response?",
            md(timely),
            "### Company public response (top 6 values)",
            md(public),
        ]
    )
    summary = out / "eda_summary.md"
    summary.write_text(text + "\n", encoding="utf-8")
    logger.info("EDA written to %s", out)
    return summary
