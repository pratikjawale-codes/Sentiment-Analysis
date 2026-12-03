from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Preserve negation, booster, and contrast words that change sentiment polarity.
_STOPWORDS = ENGLISH_STOP_WORDS - {
    "no",
    "nor",
    "not",
    "never",
    "neither",
    "hardly",
    "barely",
    "only",
    "but",
    "however",
    "very",
    "really",
    "extremely",
    "incredibly",
    "so",
    "too",
}

_CONTRACTION_RE = re.compile(
    r"\b(is|was|were|are|do|does|did|can|could|will|would|have|has|had|should)n['’]t\b"
)


def clean_text(text: str) -> str:
    """Normalize text while preserving negation, boosters, and hyphenated terms."""
    plain = re.sub(r"https?://\S+|@\w+", " ", str(text).lower())
    plain = _CONTRACTION_RE.sub(r"\1 not", plain)
    plain = re.sub(r"\bwon['’]t\b", "will not", plain)
    plain = re.sub(r"\bcan['’]t\b", "can not", plain)
    plain = re.sub(r"\bcannot\b", "can not", plain)
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)*", plain)
    return " ".join(token for token in tokens if token not in _STOPWORDS)
