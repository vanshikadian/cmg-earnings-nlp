"""
NLP layer: FinBERT sentiment, hedging score, and keyword frequency.

All scoring functions accept a plain text string and return scalar floats
(except keyword_frequencies, which returns a dict). The public entry point
is analyze_transcript(), which runs all analyses on both transcript sections
and returns a flat dict suitable for building a DataFrame row.
"""

import re
from typing import Dict, List

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Model singleton — load once, reuse across all calls
# ---------------------------------------------------------------------------

_FINBERT_MODEL_NAME = "ProsusAI/finbert"
_tokenizer = None
_model = None


def _get_finbert():
    """Lazily load FinBERT tokenizer and model (runs once per process)."""
    global _tokenizer, _model
    if _tokenizer is None:
        print(f"  Loading FinBERT ({_FINBERT_MODEL_NAME}) — this may take a moment on first run…")
        _tokenizer = AutoTokenizer.from_pretrained(_FINBERT_MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(_FINBERT_MODEL_NAME)
        _model.eval()
    return _tokenizer, _model


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> List[str]:
    """
    Naive sentence splitter that keeps sentence boundaries on punctuation.
    Good enough for earnings call prose; avoids a heavy NLP dependency.
    """
    sentences = _SENT_SPLIT_RE.split(text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 10]


# ---------------------------------------------------------------------------
# FinBERT sentiment
# ---------------------------------------------------------------------------

_LABEL_TO_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
# FinBERT max input length
_MAX_TOKENS = 512


def _score_sentence(sentence: str, tokenizer, model) -> float:
    """
    Score a single sentence with FinBERT.
    Returns a value in [-1, 1]: positive=1, neutral=0, negative=-1,
    weighted by the softmax probability of the winning class.
    """
    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=_MAX_TOKENS,
        padding=True,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = F.softmax(logits, dim=-1).squeeze()  # shape: (3,)
    # FinBERT label order: positive=0, negative=1, neutral=2 (verify with model.config.id2label)
    id2label = model.config.id2label  # {0: 'positive', 1: 'negative', 2: 'neutral'}
    score = sum(
        probs[i].item() * _LABEL_TO_SCORE.get(lbl.lower(), 0.0)
        for i, lbl in id2label.items()
    )
    return score


def finbert_sentiment(text: str) -> float:
    """
    Compute average FinBERT sentiment across all sentences in *text*.

    Returns a float in [-1, 1] where 1 = strongly positive, -1 = strongly negative.
    Returns 0.0 for empty text.
    """
    if not text or not text.strip():
        return 0.0
    tokenizer, model = _get_finbert()
    sentences = _split_sentences(text)
    if not sentences:
        return 0.0
    scores = [_score_sentence(s, tokenizer, model) for s in sentences]
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# Hedging / uncertainty score
# ---------------------------------------------------------------------------

# Qualifiers drawn from IR linguistics research on forward-looking uncertainty
_HEDGING_TERMS = [
    r"\bwe believe\b",
    r"\bwe think\b",
    r"\bshould\b",
    r"\bexpect\b",
    r"\bexpected\b",
    r"\bmay\b",
    r"\bcould\b",
    r"\bhope\b",
    r"\buncertain\b",
    r"\buncertainty\b",
    r"\banticicat\w*\b",   # anticipate, anticipated
    r"\bpotentially\b",
    r"\bpossibly\b",
    r"\bapproximately\b",
    r"\brough\w*\b",       # roughly, rough
    r"\bsubject to\b",
    r"\bif\b",
    r"\bassuming\b",
]

_HEDGING_RE = re.compile("|".join(_HEDGING_TERMS), re.IGNORECASE)


def _word_count(text: str) -> int:
    return len(text.split())


def hedging_score(text: str) -> float:
    """
    Count hedging/uncertainty qualifiers per 1 000 words.

    Returns 0.0 for empty text.
    """
    if not text or not text.strip():
        return 0.0
    wc = _word_count(text)
    if wc == 0:
        return 0.0
    hits = len(_HEDGING_RE.findall(text))
    return (hits / wc) * 1000


# ---------------------------------------------------------------------------
# Keyword frequencies
# ---------------------------------------------------------------------------

TRACKED_KEYWORDS = [
    "traffic",
    "transactions",
    "pricing",
    "value",
    "headwind",
    "confident",
    "momentum",
]

# Build individual compiled patterns for each keyword so we can report
# counts separately.
_KEYWORD_RES: Dict[str, re.Pattern] = {
    kw: re.compile(rf"\b{re.escape(kw)}\w*\b", re.IGNORECASE)
    for kw in TRACKED_KEYWORDS
}


def keyword_frequencies(text: str) -> Dict[str, float]:
    """
    Count occurrences of each tracked keyword per 1 000 words.

    Returns a dict {keyword: frequency} for every keyword in TRACKED_KEYWORDS.
    """
    if not text or not text.strip():
        return {kw: 0.0 for kw in TRACKED_KEYWORDS}
    wc = _word_count(text)
    if wc == 0:
        return {kw: 0.0 for kw in TRACKED_KEYWORDS}
    return {
        kw: (len(pat.findall(text)) / wc) * 1000
        for kw, pat in _KEYWORD_RES.items()
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def analyze_transcript(quarter: str, prepared: str, qa: str) -> Dict:
    """
    Run all NLP analyses on both transcript sections for one quarter.

    Returns a flat dict with columns:
        quarter,
        prep_sentiment, qa_sentiment,
        prep_hedging, qa_hedging,
        prep_{keyword}, qa_{keyword}  (for each keyword in TRACKED_KEYWORDS)
    """
    print(f"  Scoring {quarter} — prepared remarks…")
    prep_sent = finbert_sentiment(prepared)
    prep_hedge = hedging_score(prepared)
    prep_kw = keyword_frequencies(prepared)

    print(f"  Scoring {quarter} — Q&A…")
    qa_sent = finbert_sentiment(qa)
    qa_hedge = hedging_score(qa)
    qa_kw = keyword_frequencies(qa)

    row: Dict = {
        "quarter": quarter,
        "prep_sentiment": prep_sent,
        "qa_sentiment": qa_sent,
        "prep_hedging": prep_hedge,
        "qa_hedging": qa_hedge,
    }
    for kw in TRACKED_KEYWORDS:
        row[f"prep_{kw}"] = prep_kw[kw]
        row[f"qa_{kw}"] = qa_kw[kw]

    return row
