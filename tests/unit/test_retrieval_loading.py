"""Tests for document loading, cleaning and chunking."""

from __future__ import annotations

import docx
import pytest

from eip.exceptions import DocumentProcessingError
from eip.retrieval.chunking import chunk_document, chunk_page_text, split_sentences
from eip.retrieval.loaders import Page, clean_pages, load_document, repair_w_splits
from tests.conftest import make_pdf


def test_pdf_pages_labels_and_header_removal(tmp_path):
    path = make_pdf(
        tmp_path / "manual.pdf",
        [
            "Running Header Text\nThe bank must investigate errors within ten days.\nPage 1",
            "Running Header Text\nBilling errors must be reported within sixty days.\nPage 2",
            "Running Header Text\nCollectors may not call before eight in the morning.\nPage 3",
        ],
    )
    doc = load_document(path)
    assert [p.label for p in doc.pages] == ["p. 1", "p. 2", "p. 3"]
    assert "Running Header" not in doc.pages[1].text  # on every page -> removed
    assert "Page 2" not in doc.pages[1].text  # page-number line removed
    assert "sixty days" in doc.pages[1].text


def test_same_bytes_same_id_even_if_renamed(tmp_path):
    a = make_pdf(tmp_path / "a.pdf", ["Some content about overdraft fees and opt in rules."])
    b = tmp_path / "copy-with-another-name.pdf"
    b.write_bytes(a.read_bytes())
    assert load_document(a).doc_id == load_document(b).doc_id


def test_docx_sections_and_tables(tmp_path):
    d = docx.Document()
    d.add_heading("Fees", level=1)
    d.add_paragraph("Overdraft fees require the customer to opt in.")
    d.add_heading("Disputes", level=1)
    d.add_paragraph("Errors must be investigated within ten business days.")
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Fee", "35 dollars"
    d.save(tmp_path / "policy.docx")
    doc = load_document(tmp_path / "policy.docx")
    assert [p.label for p in doc.pages] == ["section 1", "section 2", "section 3"]
    assert "opt in" in doc.pages[0].text and "ten business days" in doc.pages[1].text
    assert "Fee | 35 dollars" in doc.pages[2].text


def test_txt_form_feed_pages_and_parts(tmp_path):
    (tmp_path / "a.txt").write_text("first page text\fsecond page text", encoding="utf-8")
    assert [p.label for p in load_document(tmp_path / "a.txt").pages] == ["page 1", "page 2"]
    (tmp_path / "b.txt").write_text("word " * 900, encoding="utf-8")
    assert [p.label for p in load_document(tmp_path / "b.txt").pages] == [
        "part 1",
        "part 2",
        "part 3",
    ]


@pytest.mark.parametrize("name", ["notes.xlsx", "missing.pdf"])
def test_unsupported_or_missing_file(tmp_path, name):
    with pytest.raises(DocumentProcessingError):
        load_document(tmp_path / name)


def test_corrupt_pdf_and_empty_text(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"not really a pdf")
    with pytest.raises(DocumentProcessingError):
        load_document(tmp_path / "bad.pdf")
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    with pytest.raises(DocumentProcessingError, match="no extractable text"):
        load_document(tmp_path / "empty.txt")


def test_clean_pages_hyphenation():
    pages = clean_pages([Page(1, "p. 1", "the regu-\nlation applies")])
    assert pages[0].text == "the regulation applies"


def test_w_split_repair_uses_document_vocabulary():
    vocab = {"two", "with", "showing", "show", "new", "loan", "how", "to"}
    out = repair_w_splits("tw o days w ith a new loan show ing how to", vocab)
    assert out == "two days with a new loan showing how to"


def test_sentences_and_bullets():
    assert split_sentences("First rule. Second rule; still second? • bullet one • bullet two") == [
        "First rule.",
        "Second rule; still second?",
        "• bullet one",
        "• bullet two",
    ]


def test_chunks_respect_limit_and_overlap():
    text = " ".join(f"Sentence number {i} has five words." for i in range(40))
    chunks = chunk_page_text(text, max_len=30, overlap=10)
    assert all(len(c.split()) <= 30 for c in chunks)
    assert len(chunks) > 5
    # consecutive chunks share their boundary sentence(s)
    assert chunks[0].split(".")[-2].strip() in chunks[1]


def test_long_sentence_is_split():
    chunks = chunk_page_text("word " * 100, max_len=30, overlap=5)
    assert all(len(c.split()) <= 30 for c in chunks) and len(chunks) >= 4


def test_chunk_document_is_page_bounded(tmp_path):
    path = make_pdf(tmp_path / "m.pdf", ["Alpha rule text. " * 30, "Beta rule text. " * 30])
    chunks = chunk_document(load_document(path), max_len=40, overlap=8, min_words=3)
    assert {c.page for c in chunks} == {1, 2}
    assert all(("Alpha" in c.text) != ("Beta" in c.text) for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
