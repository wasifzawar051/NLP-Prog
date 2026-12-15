"""Shared text-preprocessing code.

IMPORTANT: this single module is imported by BOTH train.py (training) and app.py
(Streamlit app), so new user text is cleaned in exactly the same way as the
training text.
"""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Words that carry meaning (negation) and must NOT be removed as stopwords.
NEGATIONS = {"not", "no", "nor", "never", "none", "cannot", "nobody", "nothing", "neither"}
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_LETTER_RE = re.compile(r"[^a-z\s]")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip HTML/URLs, keep letters only, collapse whitespace."""
    text = str(text).lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _NON_LETTER_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def tokenize(text: str):
    """Split cleaned text into tokens (words of 2+ letters)."""
    return [t for t in text.split() if len(t) > 1]


def preprocess(text: str) -> str:
    """Full pipeline: clean -> tokenize -> remove stopwords (keeping negations) -> join."""
    tokens = [t for t in tokenize(clean_text(text)) if t not in STOPWORDS]
    return " ".join(tokens)
