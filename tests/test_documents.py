import subprocess

import pytest

from app.intake.documents import (
    MAX_DOCUMENT_BYTES,
    DocumentLimitError,
    extract_document,
)
from app.notes.models import MAX_DOCUMENT_CHARS
from tests.document_fixtures import document, docx, pdf


def test_markdown_preserves_formatting_and_counts_unicode_characters():
    markdown = "    текст\r\n"
    markdown += "🌻" * (MAX_DOCUMENT_CHARS - len(markdown))
    assert extract_document("Notes.MARKDOWN", markdown.encode("utf-8-sig")) == markdown
    with pytest.raises(DocumentLimitError, match="100,000"):
        extract_document("Notes.md", (markdown + " ").encode())
    with pytest.raises(DocumentLimitError, match="8 MiB"):
        extract_document("Notes.md", b"x" * (MAX_DOCUMENT_BYTES + 1))


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("file.rtf", b"data"),
        ("file.md", b"\xff"),
        ("file.md", b"  \n"),
        ("file.md", b"A\x00B"),
    ],
)
def test_rejects_unreadable_inputs(name, data):
    with pytest.raises(ValueError):
        extract_document(name, data)


def test_real_pdf_with_and_without_selectable_text():
    assert extract_document("draft.pdf", pdf("A selection")) == "A selection"
    with pytest.raises(ValueError, match="selectable text"):
        extract_document("blank.pdf", pdf(""))
    with pytest.raises(ValueError):
        extract_document("partial.pdf", pdf("paragraph")[:-12])


def test_pdf_character_limit_and_native_output_limit(monkeypatch):
    monkeypatch.setattr("app.intake.documents.MAX_DOCUMENT_CHARS", 10)
    for value in ("short sentence", "x" * 65):
        with pytest.raises(DocumentLimitError):
            extract_document("report.pdf", pdf(value))


def test_pdf_timeout(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("pdftotext", kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(ValueError, match="too long"):
        extract_document("report.pdf", pdf("paragraph"))


def test_docx_preserves_paragraphs_controls_and_table_text():
    body = (
        "<w:p><w:r><w:t>Start </w:t></w:r><w:hyperlink><w:r><w:t>here</w:t>"
        "</w:r></w:hyperlink><w:r><w:tab/><w:t>now</w:t><w:br/><w:t>go</w:t></w:r></w:p>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Cell</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
    )
    assert (
        extract_document("report.docx", docx(document(body)))
        == "Start here\tnow\ngo\nCell"
    )


def test_docx_preserves_inline_hyphens():
    run = "<w:t>COVID</w:t><w:noBreakHyphen/><w:t>19 and re</w:t><w:softHyphen/><w:t>use</w:t>"
    data = docx(document(f"<w:p><w:r>{run}</w:r></w:p>"))
    assert extract_document("hyphens.docx", data) == "COVID\u201119 and re\u00aduse"


@pytest.mark.parametrize(
    "data",
    [
        b"random bytes",
        docx("<unclosed>"),
        docx("<unrelated/>"),
        docx(document("<w:p/>")),
        docx("<!DOCTYPE document>" + document("<w:p><w:r><w:t>Text</w:t></w:r></w:p>")),
        docx(
            document("<w:p><w:r><w:t>Text</w:t></w:r></w:p>"),
            "application/octet-stream",
        ),
    ],
)
def test_malformed_and_empty_docx(data):
    with pytest.raises(ValueError):
        extract_document("document.docx", data)


def test_docx_limits_unpacked_xml_and_extracted_characters():
    for text in ("x" * (MAX_DOCUMENT_CHARS + 1), " " * (MAX_DOCUMENT_BYTES + 1)):
        with pytest.raises(DocumentLimitError):
            extract_document(
                "document.docx",
                docx(document(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>")),
            )
