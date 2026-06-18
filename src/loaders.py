"""
Data loaders for transcripts, operating metrics, and stock prices.
"""
import re
import os
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import yfinance as yf


# Patterns that signal the start of the Q&A portion of an earnings call.
# Typically the operator says something like "We will now open the line for questions"
# or "Our first question comes from...". We detect the transition boundary.
_QA_BOUNDARY_PATTERNS = [
    r"(?i)(we will now|we'll now|we are now|we're now).{0,40}(open|take|begin).{0,40}question",
    r"(?i)operator[:,]?\s*(ladies and gentlemen|at this time).{0,60}question",
    r"(?i)^Q\s*&\s*A",
    r"(?i)(first question|your first question|first caller).{0,30}comes from",
    r"(?i)open.{0,20}(the floor|lines?).{0,20}question",
    r"(?i)^\s*\[?\s*question.and.answer\s*\]?\s*$",
]

_QA_COMPILED = [re.compile(p, re.MULTILINE) for p in _QA_BOUNDARY_PATTERNS]


def _find_qa_boundary(text: str) -> int:
    """Return the character index where Q&A begins, or -1 if not found."""
    earliest = -1
    for pattern in _QA_COMPILED:
        m = pattern.search(text)
        if m:
            if earliest == -1 or m.start() < earliest:
                earliest = m.start()
    return earliest


def load_transcript(path: str | Path) -> Tuple[str, str]:
    """
    Parse an earnings call transcript into (prepared_remarks, qa_section).

    The split point is detected by looking for the operator handing off to
    analysts (e.g. "We will now open the line for questions"). Everything
    before that line is considered prepared remarks; everything after is Q&A.

    Args:
        path: Path to a .txt transcript file.

    Returns:
        (prepared_remarks, qa_section) — both as plain strings.
        If no Q&A boundary is found, qa_section is an empty string.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    boundary = _find_qa_boundary(text)
    if boundary == -1:
        return text, ""
    return text[:boundary].strip(), text[boundary:].strip()


def load_all_transcripts(transcripts_dir: str | Path) -> Dict[str, Tuple[str, str]]:
    """
    Load every *.txt file in *transcripts_dir* and return a dict keyed by
    quarter label (e.g. '2024Q1' derived from the filename stem).

    Returns:
        {quarter_label: (prepared_remarks, qa_section)}
    """
    transcripts_dir = Path(transcripts_dir)
    result: Dict[str, Tuple[str, str]] = {}
    files = sorted(transcripts_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(
            f"No .txt files found in {transcripts_dir}. "
            "Place your transcript files there, named like 2024Q1.txt."
        )
    for fp in files:
        label = fp.stem  # '2024Q1'
        result[label] = load_transcript(fp)
    return result


def load_metrics(metrics_path: str | Path) -> pd.DataFrame:
    """
    Load the quarterly operating metrics CSV.

    Expected columns:
        quarter, comp_sales_growth, transaction_growth, price_mix_growth,
        restaurant_margin, new_units, guidance_note

    Returns:
        DataFrame with *quarter* as a string index and numeric columns cast
        to float where possible.
    """
    df = pd.read_csv(metrics_path)
    required = {
        "quarter",
        "comp_sales_growth",
        "transaction_growth",
        "price_mix_growth",
        "restaurant_margin",
        "new_units",
        "guidance_note",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metrics.csv is missing columns: {missing}")

    numeric_cols = [
        "comp_sales_growth",
        "transaction_growth",
        "price_mix_growth",
        "restaurant_margin",
        "new_units",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["quarter"] = df["quarter"].astype(str).str.strip()
    return df.set_index("quarter")


# Map quarter labels like '2024Q1' to approximate earnings-call dates so we can
# pull the right stock price. CMG typically reports ~4-6 weeks after quarter end.
_QUARTER_END_DATES = {
    "Q1": "-03-31",
    "Q2": "-06-30",
    "Q3": "-09-30",
    "Q4": "-12-31",
}


def quarter_to_date(label: str) -> str:
    """
    Convert '2024Q1' → '2024-03-31' (quarter-end date).

    Works for labels of the form YYYYQn or QnYYYY.
    """
    m = re.match(r"(\d{4})Q(\d)", label)
    if not m:
        m = re.match(r"Q(\d)(\d{4})", label)
        if not m:
            raise ValueError(f"Cannot parse quarter label: {label!r}")
        qnum, year = m.group(1), m.group(2)
    else:
        year, qnum = m.group(1), m.group(2)
    suffix = _QUARTER_END_DATES.get(f"Q{qnum}")
    if suffix is None:
        raise ValueError(f"Unknown quarter number Q{qnum} in {label!r}")
    return f"{year}{suffix}"


def load_stock_prices(quarters: list[str], ticker: str = "CMG") -> pd.Series:
    """
    Fetch daily closing prices for *ticker* covering all *quarters* plus a
    one-quarter buffer on each side.

    Returns:
        pd.Series indexed by pd.Timestamp with daily closing prices.
    """
    dates = [pd.Timestamp(quarter_to_date(q)) for q in quarters]
    start = min(dates) - pd.DateOffset(months=3)
    end = max(dates) + pd.DateOffset(months=3)

    raw = yf.download(ticker, start=start.strftime("%Y-%m-%d"),
                      end=end.strftime("%Y-%m-%d"), progress=False)

    if raw.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}. Check your internet connection.")

    # yfinance may return a MultiIndex column; flatten it
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    closes = raw["Close"].squeeze()
    closes.name = ticker
    return closes


def quarter_end_price(closes: pd.Series, quarter_label: str) -> float:
    """
    Return the closing price on or just before the quarter-end date.

    Args:
        closes: Daily closes from load_stock_prices.
        quarter_label: E.g. '2024Q1'.

    Returns:
        float closing price.
    """
    target = pd.Timestamp(quarter_to_date(quarter_label))
    # find the last trading day on or before the quarter end
    available = closes.index[closes.index <= target]
    if available.empty:
        raise ValueError(
            f"No stock data on or before {target.date()} for quarter {quarter_label}."
        )
    return float(closes.loc[available[-1]])
