# CMG Earnings-Call Analysis — Findings (memo source)

**Window:** 2024Q3 → 2026Q1 (7 consecutive quarters)
**Data:** Real Motley Fool / Seeking Alpha transcripts + reported operating metrics + yfinance quarter-end closes.

---

## Headline finding

**Lead/lag: Pearson r = +0.886, p = 0.019** (this-quarter Q&A sentiment → next-quarter transaction growth).

Management's **unscripted Q&A tone leads the traffic number by one quarter** — and the result is statistically significant even at n=7. Read it as a *directional, evidence-backed pattern*, not a law (small sample).

The mechanism is visible in the data: Q&A sentiment cracked to its low (**0.145**) in **2024Q4** — the quarter *before* transactions first went negative (−2.3% in 2025Q1, then −4.9% in 2025Q2). The language deteriorated ahead of the metric.

---

## The prepared-vs-Q&A gap (the strongest pitch angle)

| Quarter | Prepared | Q&A | Gap | Transaction growth |
|---|---|---|---|---|
| 2024Q3 | 0.37 | 0.26 | 0.11 | +3.3% |
| 2024Q4 | 0.34 | **0.15** | 0.19 | +4.0% |
| 2025Q1 | 0.40 | **0.16** | **0.24** | −2.3% |
| 2025Q2 | 0.36 | 0.18 | 0.18 | −4.9% |
| 2025Q3 | 0.31 | 0.19 | 0.12 | −0.8% |
| 2025Q4 | 0.41 | 0.20 | 0.21 | −3.2% |
| 2026Q1 | **0.48** | 0.20 | **0.28** | +0.6% |

Management's **scripted remarks stayed relentlessly upbeat** (prepared sentiment actually peaked at **0.48 in 2026Q1**), while **unscripted Q&A tone never recovered above ~0.20**. The gap was widest (0.24–0.28) in the two inflection quarters — 2025Q1 (traffic first turned negative) and 2026Q1 (the claimed recovery). Translation: *when the script is most optimistic, the answers are most guarded.*

---

## Defensive-language tells (keyword freq, Q&A, per 1,000 words)

- **"confident"** appears almost exclusively in the down quarters — asserted most when results are worst.
- **"value"** stays elevated throughout — leaned on hardest as traffic fell.
- **"transactions"** spikes in 2025Q4 — they talk about the metric most when defending it.
- **Hedging** is *highest* in good quarters (forward guidance) and *lowest* in crisis (flat declarative defense) — so hedging is a weak lead signal here; sentiment is the clean one. (Chart 2 reads noisy — say so.)

---

## The narrative arc (pitch spine)

Stock fell from ~$60 → ~$32 (−47%) over the window. Three acts:
1. **Denial (2024Q3–Q4):** traffic still +3–4%, but Q&A tone quietly cracked — the leading tell.
2. **Capitulation (2025Q1–Q4):** traffic −2.3 → −4.9 → −0.8 → −3.2%; margin 27.4% → 23.4%; stock halved. Language turned to "value"/"confident."
3. **Tentative inflection (2026Q1):** traffic back to +0.6%, prepared remarks at peak optimism — **but Q&A tone stayed guarded and the stock kept sliding to new lows.**

**The debate this sets up:** is 2026Q1's positive traffic a real turn (buy) or scripted optimism the Q&A tone doesn't confirm (value trap)? The model gives evidence on both sides.

---

## Limitations (methodology footnote)

1. n=7 — directional, not proof.
2. FinBERT compresses to a narrow band (0.15–0.48); *relative* moves matter, not absolute levels.
3. Transcripts are third-party (possible transcription error) — cite 10-Q/press releases for hard financials.
4. transaction_growth values are reported comps where disclosed; 2025Q1/Q2 transaction splits are derived (comp − price/mix) and rounded.
