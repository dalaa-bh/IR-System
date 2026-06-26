"""
Common text-preprocessing utilities shared across all services.
"""
from __future__ import annotations

import re
import string
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data on first import
for _pkg in ("punkt", "stopwords", "wordnet", "averaged_perceptron_tagger", "omw-1.4", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if "punkt" in _pkg else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

_STEMMER    = PorterStemmer()
_LEMMATIZER = WordNetLemmatizer()
_STOPWORDS  = set(stopwords.words("english"))
_PUNCT_RE   = re.compile(r"[^\w\s]")
_DIGIT_RE   = re.compile(r"\d+")


def clean_text(text: str) -> str:
    """Remove HTML tags and normalize whitespace."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess(
    text: str,
    *,
    lowercase: bool = True,
    remove_punctuation: bool = True,
    remove_stopwords: bool = True,
    stem: bool = False,
    lemmatize: bool = True,
) -> str:
    """Full preprocessing pipeline for a single text string."""
    text = clean_text(text)
    if lowercase:
        text = text.lower()
    if remove_punctuation:
        text = _PUNCT_RE.sub(" ", text)
        text = _DIGIT_RE.sub(" ", text)
    tokens = word_tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    if stem:
        tokens = [_STEMMER.stem(t) for t in tokens]
    elif lemmatize:
        tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def preprocess_batch(
    texts: List[str],
    **kwargs,
) -> List[str]:
    """Preprocess a list of texts with the same settings."""
    return [preprocess(t, **kwargs) for t in texts]


def tokenize(text: str) -> List[str]:
    """Return a list of lowercase word tokens (no stopword removal)."""
    text = clean_text(text.lower())
    text = _PUNCT_RE.sub(" ", text)
    return [t for t in text.split() if len(t) > 1]


def tokenize_preprocessed(processed_text: str) -> List[str]:
    """Split an already-preprocessed string into tokens."""
    return processed_text.split()
