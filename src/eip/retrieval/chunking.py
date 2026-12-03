"""Split loaded documents into overlapping, page-bounded chunks for embedding.

Rules:
* A chunk never crosses a page (or section) boundary, so it cites exactly one source page.
* Chunks are built from whole sentences (bullets count as sentence starts) up to
  ``max_tokens`` tokens of the embedding model's own tokenizer. A longer sentence is split.
* Consecutive chunks of a page share about ``overlap_tokens`` tokens, so a fact that
  straddles a boundary appears whole in at least one chunk.
* Size is measured in real tokens, not words. Milestone 7 measured why: legal text with
  citations such as "12 CFR 1022.72(b)(2)" runs to about 1.4 tokens per word, so
  180-word chunks overflowed MiniLM's 256-token window 21% of the time and were cut off.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

from eip.retrieval.loaders import LoadedDocument

# Sentence ends at . ! ? ; followed by a space and a likely sentence start, or at a bullet.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"“•])|\s+(?=•)")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    page_label: str
    chunk_index: int  # position of the chunk within its page
    text: str

    @property
    def metadata(self) -> dict:
        data = asdict(self)
        data.pop("text")
        data.pop("chunk_id")
        return data


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


LengthFn = Callable[[str], int]


def word_length(text: str) -> int:
    return len(text.split())


def _pieces(sentence: str, max_len: int, length: LengthFn) -> list[str]:
    """Split one over-long sentence into word runs that each fit ``max_len``."""
    if length(sentence) <= max_len:
        return [sentence]
    pieces, current = [], []
    for word in sentence.split():
        if current and length(" ".join([*current, word])) > max_len:
            pieces.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_page_text(
    text: str, max_len: int, overlap: int, length: LengthFn = word_length
) -> list[str]:
    """Greedy sentence packing with sentence-level overlap; no chunk exceeds ``max_len``."""
    units = [p for s in split_sentences(text) for p in _pieces(s, max_len, length)]
    sizes = [length(u) for u in units]
    chunks: list[str] = []
    current: list[int] = []  # indices into units
    for i in range(len(units)):
        size = sum(sizes[j] for j in current)
        if current and size + sizes[i] > max_len:
            chunks.append(" ".join(units[j] for j in current))
            carried: list[int] = []
            for j in reversed(current):  # carry trailing sentences as overlap
                if sum(sizes[k] for k in carried) + sizes[j] > overlap:
                    break
                carried.insert(0, j)
            # Drop the overlap if it would push the next chunk past the limit.
            if sum(sizes[k] for k in carried) + sizes[i] > max_len:
                carried = []
            current = carried
        current.append(i)
    if current:
        chunks.append(" ".join(units[j] for j in current))
    return chunks


def chunk_document(
    document: LoadedDocument,
    max_len: int,
    overlap: int,
    min_words: int,
    length: LengthFn = word_length,
) -> list[Chunk]:
    """Chunk every page. ``length`` measures size (default: words; pipeline: model tokens)."""
    chunks: list[Chunk] = []
    for page in document.pages:
        texts = [
            t
            for t in chunk_page_text(page.text, max_len, overlap, length)
            if len(t.split()) >= min_words
        ]
        for i, text in enumerate(texts):
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}-{page.number}-{i}",
                    doc_id=document.doc_id,
                    filename=document.filename,
                    page=page.number,
                    page_label=page.label,
                    chunk_index=i,
                    text=text,
                )
            )
    return chunks
