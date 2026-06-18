# Chipotle (CMG) Earnings-Call NLP → Sell

📄 **[Full investment memo (PDF)](CMG_investment_memo.pdf)**

I built a FinBERT pipeline to test whether the language management uses on Chipotle's earnings calls leads the company's actual traffic. It does — unscripted Q&A tone leads next-quarter transaction growth by one quarter (r ≈ 0.87, p = 0.02 across 7 quarters) — and once you line the tone up against the numbers and the stock, the call is **Sell**.

## The finding

This-quarter Q&A sentiment correlates with *next*-quarter transaction growth at **r = +0.886 (p = 0.019)**: how guarded management sounds in the Q&A shows up in the traffic number a quarter later. The more telling signal is the gap between the two halves of each call — prepared remarks stayed upbeat the whole way down (peaking at 0.48 in 2026Q1, with the stock near its lows), while Q&A tone never climbed back above ~0.20. That gap was widest in exactly the two quarters traffic inflected: 2025Q1, when comps first turned negative, and 2026Q1, the quarter management called a recovery. Scripted optimism, guarded answers, and the unscripted half tracked reality better. See [Chart 1](output/chart1_sentiment_growth_price.png) — Q&A sentiment, transaction growth, and the indexed stock price on a shared quarterly axis.

## How it works

`main.py` runs five steps. It loads each transcript from `/transcripts` and splits it into prepared remarks vs. Q&A by detecting the operator's handoff to analysts. It scores both sections separately: sentence-level FinBERT (`ProsusAI/finbert`) averaged per section, a hedging score (uncertainty qualifiers per 1,000 words), and keyword frequencies for a fixed watchlist (traffic, value, confident, headwind, etc.). It merges those features with the quarterly operating metrics and the quarter-end CMG close pulled from yfinance, then runs the lead/lag test (this-quarter Q&A sentiment vs. next-quarter transaction growth) and writes `output/master.csv` plus the charts. One signal that didn't survive: **hedging was noisy and I excluded it from the thesis** — it ran *high* in the good quarters (forward guidance) and *low* in the bad ones (flat declarative defense), the opposite of what you'd want from a stress signal. [Chart 2](output/chart2_hedging_vs_next_comp.png) plots hedging vs. next-quarter comps so you can see the scatter for yourself.

## Data and method notes

- **7 quarters (2024Q3–2026Q1).** This is a directional read, not a proof — n is small, so treat the correlation as a pattern worth acting on, not a law.
- **FinBERT compresses earnings-call prose into a narrow band** (roughly 0.15–0.48 here; calls are professionally upbeat). The *relative* moves and the prepared-vs-Q&A gap carry the signal, not the absolute levels.
- **All hard financials reconciled to CMG filings.** Transaction-growth figures are reported comps from the earnings press releases; the few derived splits are noted in `output/FINDINGS.md`. Transcripts are third-party (Motley Fool / Seeking Alpha) and used only for language analysis.

## Run it

```bash
pip install -r requirements.txt
python3 main.py
```

Outputs land in `output/`: `master.csv`, the two charts, and `FINDINGS.md` (the working notes behind the memo).

---

📄 **[Read the full investment memo (PDF)](CMG_investment_memo.pdf)** for the valuation work and the Sell case in full.
