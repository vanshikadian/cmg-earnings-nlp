"""
Chart generation: two publication-quality matplotlib figures saved to /output.

Chart 1 — Sentiment, Transaction Growth, and Stock Price on a shared quarter axis.
Chart 2 — Hedging Score vs Next-Quarter Comp Sales Growth.
"""

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; works in headless environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


_STYLE = {
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
}


def _apply_style():
    plt.rcParams.update(_STYLE)


def chart_sentiment_growth_price(
    master: pd.DataFrame,
    output_dir: str | Path,
    filename: str = "chart1_sentiment_growth_price.png",
) -> Path:
    """
    Three-panel chart sharing a quarter x-axis:
      Top    — Q&A FinBERT sentiment (left axis)
      Middle — transaction_growth % (left axis)
      Bottom — CMG stock price, normalized to first observation (right axis)

    Args:
        master:     Master DataFrame indexed by quarter (sorted).
        output_dir: Directory to save the PNG.
        filename:   Output filename.

    Returns:
        Path to the saved PNG.
    """
    _apply_style()
    quarters = master.index.tolist()
    x = np.arange(len(quarters))

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    fig.suptitle(
        "CMG Earnings Call Analysis\nQ&A Sentiment · Transaction Growth · Stock Price",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # --- Panel 1: Q&A sentiment ---
    ax1 = axes[0]
    s = master["qa_sentiment"].values
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in s]
    ax1.bar(x, s, color=colors, width=0.6, label="Q&A Sentiment")
    ax1.axhline(0, color="#333333", linewidth=0.8, linestyle="--")
    ax1.set_ylabel("FinBERT Sentiment\n(−1 to +1)", fontsize=9)
    ax1.set_ylim(-1.0, 1.0)
    _add_quarter_labels(ax1, x, quarters)

    # --- Panel 2: transaction growth ---
    ax2 = axes[1]
    tg = master["transaction_growth"].values
    ax2.plot(x, tg, color="#264653", marker="o", linewidth=2, markersize=5,
             label="Transaction Growth %")
    ax2.axhline(0, color="#333333", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("Transaction Growth\n(%)", fontsize=9)
    _add_quarter_labels(ax2, x, quarters)

    # --- Panel 3: stock price (normalized) ---
    ax3 = axes[2]
    sp = master["stock_price"].values.astype(float)
    sp_norm = sp / sp[~np.isnan(sp)][0] * 100  # index to 100
    ax3.plot(x, sp_norm, color="#e9c46a", marker="s", linewidth=2, markersize=5,
             label="CMG Price (indexed 100)")
    ax3.set_ylabel("Stock Price\n(Indexed, 1st obs=100)", fontsize=9)
    ax3.set_xlabel("Quarter", fontsize=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(quarters, rotation=45, ha="right", fontsize=8)

    for ax in axes:
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    plt.tight_layout()
    out = Path(output_dir) / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


def chart_hedging_vs_next_comp(
    hedge_df: pd.DataFrame,
    output_dir: str | Path,
    filename: str = "chart2_hedging_vs_next_comp.png",
) -> Path:
    """
    Scatter + trend line: Q&A hedging score (x) vs next-quarter comp sales growth (y).

    Includes quarter labels on each point and a linear trend line.

    Args:
        hedge_df:   DataFrame with columns qa_hedging and next_comp_sales_growth,
                    indexed by quarter.
        output_dir: Directory to save the PNG.
        filename:   Output filename.

    Returns:
        Path to the saved PNG.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.suptitle(
        "CMG: Does Hedging Language Lead Comp Sales?\n"
        "Q&A Hedging Score → Next-Quarter Comp Sales Growth",
        fontsize=13,
        fontweight="bold",
    )

    x = hedge_df["qa_hedging"].values
    y = hedge_df["next_comp_sales_growth"].values
    quarters = hedge_df.index.tolist()

    ax.scatter(x, y, color="#264653", s=80, zorder=3)
    for i, q in enumerate(quarters):
        ax.annotate(
            q,
            (x[i], y[i]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7.5,
            color="#555555",
        )

    # Linear trend line
    if len(x) >= 3:
        m, b = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, m * x_line + b, color="#e76f51", linewidth=1.5,
                linestyle="--", label=f"Trend (slope={m:.2f})")
        ax.legend(fontsize=9)

    ax.axhline(0, color="#AAAAAA", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Q&A Hedging Score (qualifiers per 1 000 words)", fontsize=10)
    ax.set_ylabel("Next-Quarter Comp Sales Growth (%)", fontsize=10)

    plt.tight_layout()
    out = Path(output_dir) / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


def _add_quarter_labels(ax, x, quarters):
    """Helper: set x-tick labels on an axes without the x-axis label (shared axis)."""
    ax.set_xticks(x)
    ax.set_xticklabels(quarters, rotation=45, ha="right", fontsize=8)
