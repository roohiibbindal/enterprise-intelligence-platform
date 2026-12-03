"""Text normalization for the NLP components.

Two levels, used consistently everywhere:

* ``normalize_text``: what a person would still recognize as the original narrative.
  Unicode normalized (NFKC), curly quotes and dashes made plain, bytes-literal artifacts
  and escaped newlines removed, whitespace collapsed. Case, redactions and amounts kept.
  Used for entity extraction and for display.
* ``model_text``: input for bag-of-words models. ``normalize_text`` plus lowercase, and
  ``{$...}`` amounts / ``XXXX`` redactions replaced by single placeholder words.
"""

from __future__ import annotations

import unicodedata

from eip.data.clean import clean_narrative
from eip.features.text import preprocess_for_tfidf

_PUNCT_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalize_text(text: str) -> str:
    """Readable, normalized narrative (see module docstring)."""
    text = unicodedata.normalize("NFKC", str(text)).translate(_PUNCT_MAP)
    return clean_narrative(text)


def model_text(text: str) -> str:
    """Lowercased narrative with amount and redaction placeholders, for TF-IDF models."""
    return preprocess_for_tfidf(normalize_text(text))
