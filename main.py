"""
CMG Earnings Call Analyzer — main entry point.

Run with:
    python main.py

Requires:
    /transcripts/*.txt   — earnings call transcripts, named like 2024Q1.txt
    /data/metrics.csv    — quarterly operating metrics

Outputs (written to /output):
    master.csv                          — merged NLP + metrics + stock price
    chart1_sentiment_growth_price.png   — Q&A sentiment, txn growth, stock price
    chart2_hedging_vs_next_comp.png     — hedging score vs next-qtr comp sales
"""

import sys
from pathlib import Path

import pandas as pd

# Resolve project root regardless of working directory
ROOT = Path(__file__).parent
TRANSCRIPTS_DIR = ROOT / "transcripts"
METRICS_PATH = ROOT / "data" / "metrics.csv"
OUTPUT_DIR = ROOT / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

# Local package
sys.path.insert(0, str(ROOT))
from src import loaders, nlp, analysis, charts


def main():
    print("\n=== CMG Earnings Call Analyzer ===\n")

    # ------------------------------------------------------------------
    # 1. Load transcripts
    # ------------------------------------------------------------------
    print("[1/5] Loading transcripts…")
    transcripts = loaders.load_all_transcripts(TRANSCRIPTS_DIR)
    quarters_in_order = sorted(transcripts.keys())
    print(f"      Found {len(quarters_in_order)} quarters: {quarters_in_order}")

    # ------------------------------------------------------------------
    # 2. Load operating metrics
    # ------------------------------------------------------------------
    print("\n[2/5] Loading operating metrics…")
    metrics = loaders.load_metrics(METRICS_PATH)
    print(f"      Loaded metrics for quarters: {metrics.index.tolist()}")

    # ------------------------------------------------------------------
    # 3. Pull stock prices
    # ------------------------------------------------------------------
    print("\n[3/5] Fetching CMG stock prices from Yahoo Finance…")
    closes = loaders.load_stock_prices(quarters_in_order, ticker="CMG")
    print(f"      Price history: {closes.index[0].date()} → {closes.index[-1].date()}")

    # ------------------------------------------------------------------
    # 4. NLP analysis — sentence-level FinBERT is the slow step
    # ------------------------------------------------------------------
    print("\n[4/5] Running NLP analysis (FinBERT + hedging + keywords)…")
    nlp_rows = []
    for quarter in quarters_in_order:
        prepared, qa = transcripts[quarter]
        print(f"  Quarter: {quarter}")
        row = nlp.analyze_transcript(quarter, prepared, qa)
        nlp_rows.append(row)

    # ------------------------------------------------------------------
    # 5. Build master DataFrame, charts, and summary
    # ------------------------------------------------------------------
    print("\n[5/5] Building master DataFrame and generating outputs…")
    master = analysis.build_master(
        nlp_rows, metrics, closes, loaders.quarter_end_price
    )

    master_path = OUTPUT_DIR / "master.csv"
    master.to_csv(master_path)
    print(f"  Saved master data: {master_path}")

    hedge_df = analysis.hedging_vs_next_comp(master)

    charts.chart_sentiment_growth_price(master, OUTPUT_DIR)
    charts.chart_hedging_vs_next_comp(hedge_df, OUTPUT_DIR)

    analysis.print_summary(master)

    print(f"All outputs written to: {OUTPUT_DIR.resolve()}\n")


if __name__ == "__main__":
    main()
