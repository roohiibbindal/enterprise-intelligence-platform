"""Load PDF, DOCX and TXT documents into pages of clean text with citable page labels.

Each document gets a ``doc_id`` derived from a hash of its bytes: the same file uploaded
twice (even under another name) is recognized and not indexed twice.

Page labels, so every answer can cite its source:
* PDF: the page number (``p. 28``), counted from the first page of the file.
* DOCX: Word files have no fixed pages, so the text is split at headings
  (``section 3``); without headings, into parts of about 400 words (``part 2``).
* TXT: split at form-feed characters if present (``page 2``), otherwise into parts of
  about 400 words.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from eip.exceptions import DocumentProcessingError

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".pdf", ".docx", ".txt")
_PART_WORDS = 400


@dataclass
class Page:
    number: int  # 1-based position of the page/section in the document
    label: str  # how to cite it: "p. 28", "section 3", "part 2"
    text: str


@dataclass
class LoadedDocument:
    doc_id: str
    filename: str
    file_type: str
    pages: list[Page] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(len(p.text.split()) for p in self.pages)


def file_id(data: bytes) -> str:
    """First 16 hex characters of the SHA-256 of the file's bytes."""
    return hashlib.sha256(data).hexdigest()[:16]


# ----------------------------------------------------------------------------- cleaning
# pypdf sometimes splits words after the letter "w" in some fonts ("tw o", "w ith",
# "show ing"): measured in the CFPB EFTA procedures. See repair_w_splits().
_W_SPLIT = re.compile(r"\b([A-Za-z]*w) ([a-z]+)\b")
_WORD = re.compile(r"[A-Za-z]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_PAGE_NUMBER_LINE = re.compile(r"^\s*(page\s*)?\d+(\s*of\s*\d+)?\s*$", re.IGNORECASE)


def _line_key(line: str) -> str:
    """Header/footer lines differ only in their page number; compare them without digits."""
    return re.sub(r"\d+", "#", " ".join(line.split())).lower()


def repair_w_splits(text: str, vocabulary: set[str]) -> str:
    """Join "tw o" -> "two" only where the joined word appears intact in the same document.

    Using the document as its own dictionary keeps real word pairs ("new loan", "how to")
    untouched: "newloan" never appears in the document, so it is never created.
    """

    def join(match: re.Match) -> str:
        left, right = match.group(1), match.group(2)
        joined = (left + right).lower()
        fragment = left.lower() not in vocabulary or right.lower() not in vocabulary
        if joined in vocabulary and (fragment or len(left) <= 2 or len(right) <= 3):
            return left + right
        return match.group(0)

    return _W_SPLIT.sub(join, text)


def clean_pages(pages: list[Page]) -> list[Page]:
    """Normalize text and remove running headers, footers and page-number lines.

    A line (ignoring digits) that appears on at least half of the pages of a document with
    three or more pages is treated as a header or footer: it would otherwise repeat in
    every chunk and distort similarity search.
    """
    repeated: set[str] = set()
    if len(pages) >= 3:
        counts = Counter(
            key
            for p in pages
            for key in {_line_key(ln) for ln in p.text.splitlines() if ln.strip()}
        )
        repeated = {key for key, n in counts.items() if n >= len(pages) / 2}

    cleaned = []
    for page in pages:
        text = unicodedata.normalize("NFKC", page.text)
        text = _HYPHEN_BREAK.sub(r"\1\2", text)  # "regu-\nlation" -> "regulation"
        lines = [
            ln
            for ln in text.splitlines()
            if ln.strip() and _line_key(ln) not in repeated and not _PAGE_NUMBER_LINE.match(ln)
        ]
        cleaned.append(Page(page.number, page.label, " ".join(" ".join(lines).split())))

    vocabulary = {w.lower() for p in cleaned for w in _WORD.findall(p.text)}
    for page in cleaned:
        page.text = repair_w_splits(page.text, vocabulary)
    return cleaned


# ------------------------------------------------------------------------------ loaders
def _split_parts(text: str, label: str) -> list[Page]:
    words = text.split()
    parts = [" ".join(words[i : i + _PART_WORDS]) for i in range(0, len(words), _PART_WORDS)]
    return [Page(i, f"{label} {i}", part) for i, part in enumerate(parts, 1)] or [
        Page(1, f"{label} 1", "")
    ]


def _load_pdf(path: Path) -> list[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentProcessingError(f"{path.name} is password-protected")
        return [
            Page(i, f"p. {i}", page.extract_text() or "") for i, page in enumerate(reader.pages, 1)
        ]
    except PdfReadError as exc:
        raise DocumentProcessingError(f"{path.name} is not a readable PDF: {exc}") from exc


def _load_docx(path: Path) -> list[Page]:
    import docx

    try:
        document = docx.Document(str(path))
    except Exception as exc:  # python-docx raises several unrelated types for bad files
        raise DocumentProcessingError(f"{path.name} is not a readable DOCX: {exc}") from exc

    sections: list[list[str]] = [[]]
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if (
            para.style is not None
            and para.style.name.lower().startswith("heading")
            and sections[-1]
        ):
            sections.append([])
        sections[-1].append(text)
    for table in document.tables:  # table text goes at the end, row by row
        rows = [" | ".join(c.text.strip() for c in row.cells) for row in table.rows]
        sections.append([r for r in rows if r.strip(" |")])

    sections = [s for s in sections if s]
    if len(sections) > 1:
        return [Page(i, f"section {i}", "\n".join(s)) for i, s in enumerate(sections, 1)]
    return _split_parts("\n".join(sections[0]) if sections else "", "part")


def _load_txt(path: Path) -> list[Page]:
    text = path.read_bytes().decode("utf-8", errors="replace")
    if "\f" in text:
        return [Page(i, f"page {i}", t) for i, t in enumerate(text.split("\f"), 1) if t.strip()]
    return _split_parts(text, "part")


def load_document(path: Path) -> LoadedDocument:
    """Load and clean one file. Raises ``DocumentProcessingError`` on any problem."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentProcessingError(
            f"{path.name}: unsupported type '{suffix}'. Supported: {SUPPORTED_SUFFIXES}"
        )
    if not path.is_file():
        raise DocumentProcessingError(f"File not found: {path}")
    loader = {".pdf": _load_pdf, ".docx": _load_docx, ".txt": _load_txt}[suffix]
    pages = clean_pages(loader(path))
    document = LoadedDocument(file_id(path.read_bytes()), path.name, suffix[1:], pages)
    if document.word_count == 0:
        raise DocumentProcessingError(
            f"{path.name}: no extractable text (a scanned PDF needs OCR, which is not included)"
        )
    return document
