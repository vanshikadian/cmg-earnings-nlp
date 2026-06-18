"""
Analysis layer: merge NLP + metrics + stock price, run lead/lag checks,
and print the text summary used to write the investment memo.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def build_master(
    nlp_rows: List[dict],
    metrics: pd.DataFrame,
    closes: "pd.Series",
    quarter_end_price_fn,
) -> pd.DataFrame:
    """
    Merge NLP features, operating metrics, and quarter-end stock price into
    one master DataFrame, one row per quarter, sorted chronologically.

    Args:
        nlp_rows:              List of dicts from nlp.analyze_transcript().
        metrics:               DataFrame from loaders.load_metrics() (index=quarter).
        closes:                Daily stock closes from loaders.load_stock_prices().
        quarter_end_price_fn:  loaders.quarter_end_price (passed in to avoid circular import).

    Returns:
        master DataFrame with all columns merged and sorted by quarter.
    """
    nlp_df = pd.DataFrame(nlp_rows).set_index("quarter")

    # Attach quarter-end stock price
    stock_prices = {}
    for q in nlp_df.index:
        try:
            stock_prices[q] = quarter_end_price_fn(closes, q)
        except ValueError as e:
            print(f"  Warning: {e}")
            stock_prices[q] = np.nan
    nlp_df["stock_price"] = pd.Series(stock_prices)

    master = nlp_df.join(metrics, how="left")
    master = master.sort_index()
    return master


def lead_lag_correlation(master: pd.DataFrame) -> Tuple[float, float]:
    """
    Correlate this-quarter Q&A sentiment with *next*-quarter transaction growth.

    Shifts transaction_growth up by one quarter so that row i holds:
      qa_sentiment[i], transaction_growth[i+1]

    Returns:
        (pearson_r, p_value) — NaN-safe.
    """
    df = master[["qa_sentiment", "transaction_growth"]].copy()
    df["next_txn_growth"] = df["transaction_growth"].shift(-1)
    df = df.dropna(subset=["qa_sentiment", "next_txn_growth"])
    if len(df) < 3:
        return (np.nan, np.nan)
    r, p = pearsonr(df["qa_sentiment"], df["next_txn_growth"])
    return float(r), float(p)


def hedging_vs_next_comp(master: pd.DataFrame) -> pd.DataFrame:
    """
    Build the DataFrame used for the hedging-vs-next-comp chart.

    Returns a DataFrame with qa_hedging and next_quarter_comp_sales_growth.
    """
    df = master[["qa_hedging", "comp_sales_growth"]].copy()
    df["next_comp_sales_growth"] = df["comp_sales_growth"].shift(-1)
    return df.dropna(subset=["qa_hedging", "next_comp_sales_growth"])


def biggest_tone_shifts(master: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """
    Identify the *n* quarters with the largest absolute quarter-over-quarter
    change in Q&A sentiment.

    Returns a DataFrame sorted by |delta_qa_sentiment| descending.
    """
    df = master[["qa_sentiment"]].copy()
    df["delta_qa_sentiment"] = df["qa_sentiment"].diff()
    df["abs_delta"] = df["delta_qa_sentiment"].abs()
    return (
        df.dropna(subset=["delta_qa_sentiment"])
        .nlargest(n, "abs_delta")
        .drop(columns="abs_delta")
    )


def print_summary(master: pd.DataFrame) -> None:
    """
    Print a concise text summary suitable for drafting an investment memo.
    Covers the lead/lag correlation and the biggest tone shifts.
    """
    r, p = lead_lag_correlation(master)
    shifts = biggest_tone_shifts(master, n=3)

    print("\n" + "=" * 65)
    print("CMG EARNINGS CALL ANALYSIS — SUMMARY")
    print("=" * 65)

    print("\n[LEAD/LAG CHECK]")
    if np.isnan(r):
        print("  Insufficient data to compute correlation.")
    else:
        direction = "positive" if r > 0 else "negative"
        print(
            f"  Pearson r (this-qtr Q&A sentiment → next-qtr transaction growth): "
            f"{r:+.3f}  (p={p:.3f})"
        )
        significance = "statistically significant (p<0.05)" if p < 0.05 else "not statistically significant"
        print(f"  Direction: {direction}   Significance: {significance}")
        if r > 0.4 and p < 0.10:
            print(
                "  Interpretation: Management tone in Q&A appears to LEAD transaction "
                "growth — more positive quarters preceded stronger traffic numbers."
            )
        elif r < -0.4 and p < 0.10:
            print(
                "  Interpretation: More cautious Q&A tone preceded stronger transaction "
                "growth — possible conservatism in guidance language."
            )
        else:
            print(
                "  Interpretation: No strong predictive relationship between Q&A tone "
                "and next-quarter transaction growth in this sample."
            )

    print("\n[BIGGEST TONE SHIFTS (Q&A Sentiment, QoQ)]")
    if shifts.empty:
        print("  Not enough quarters to compute shifts.")
    else:
        for quarter, row in shifts.iterrows():
            direction = "↑" if row["delta_qa_sentiment"] > 0 else "↓"
            print(
                f"  {quarter}: Δ = {row['delta_qa_sentiment']:+.3f} {direction}   "
                f"(sentiment level: {row['qa_sentiment']:.3f})"
            )

    print("\n[MASTER DATA SNAPSHOT]")
    cols = [
        "qa_sentiment",
        "prep_sentiment",
        "qa_hedging",
        "transaction_growth",
        "comp_sales_growth",
        "restaurant_margin",
        "stock_price",
    ]
    display_cols = [c for c in cols if c in master.columns]
    print(master[display_cols].to_string(float_format=lambda x: f"{x:.2f}"))
    print("=" * 65 + "\n")
