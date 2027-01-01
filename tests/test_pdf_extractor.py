"""Tests for PDF text extraction."""

import pytest

from app.core.exceptions import InvalidDocumentError, NoExtractableTextError
from app.ingestion.pdf_extractor import clean_text, compute_document_id, extract_pdf
from tests.conftest import PdfFactory


def test_extracts_text_per_page_with_one_based_page_numbers(make_pdf: PdfFactory) -> None:
    data = make_pdf(["Alpha page content.", "Beta page content.", "Gamma page content."])

    document = extract_pdf(data, "report.pdf")

    assert document.filename == "report.pdf"
    assert document.page_count == 3
    assert [page.page_number for page in document.pages] == [1, 2, 3]
    assert document.pages[0].text == "Alpha page content."
    assert document.pages[1].text == "Beta page content."
    assert document.pages[2].text == "Gamma page content."
    assert document.empty_pages == ()


def test_blank_and_image_only_pages_are_reported_but_not_extracted(
    make_pdf: PdfFactory,
) -> None:
    data = make_pdf(["First page.", "", "", "Fourth page."], image_only_pages=(3,))

    document = extract_pdf(data, "mixed.pdf")

    assert document.page_count == 4
    assert [page.page_number for page in document.pages] == [1, 4]
    assert document.empty_pages == (2, 3)


def test_words_hyphenated_across_lines_are_rejoined(make_pdf: PdfFactory) -> None:
    data = make_pdf(["The retrieval pipe-\nline is fast."])

    document = extract_pdf(data, "hyphen.pdf")

    assert document.pages[0].text == "The retrieval pipeline is fast."


def test_hyphen_before_non_lowercase_continuation_is_preserved() -> None:
    assert clean_text("Cases of COVID-\n19 rose.") == "Cases of COVID-\n19 rose."
    assert clean_text("See Part-\nB for details.") == "See Part-\nB for details."


def test_document_id_is_deterministic_and_content_based(make_pdf: PdfFactory) -> None:
    first = make_pdf(["Same content."])
    other = make_pdf(["Different content."])

    assert extract_pdf(first, "a.pdf").document_id == compute_document_id(first)
    assert compute_document_id(first) == compute_document_id(bytes(first))
    assert compute_document_id(first) != compute_document_id(other)


def test_clean_text_normalizes_whitespace_but_keeps_paragraphs() -> None:
    raw = "  Line\tone   with  spaces \n\n\n\nSecond\u00a0paragraph\x00 \n"

    assert clean_text(raw) == "Line one with spaces\n\nSecond paragraph"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "is empty"),
        (b"Just some plain text, not a PDF.", "is not a PDF"),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 100, "is not a PDF"),
        (b"%PDF-1.7\nthis is not a real pdf body", "corrupted"),
    ],
    ids=["empty", "plain-text", "png", "corrupted-body"],
)
def test_invalid_files_raise_invalid_document_error(data: bytes, message: str) -> None:
    with pytest.raises(InvalidDocumentError, match=message):
        extract_pdf(data, "bad.pdf")


def test_encrypted_pdf_is_rejected(make_pdf: PdfFactory) -> None:
    data = make_pdf(["Secret content."], password="s3cret")

    with pytest.raises(InvalidDocumentError, match="password-protected"):
        extract_pdf(data, "locked.pdf")


def test_pdf_with_only_blank_pages_raises_no_text_error(make_pdf: PdfFactory) -> None:
    data = make_pdf(["", ""])

    with pytest.raises(NoExtractableTextError, match="blank.pdf"):
        extract_pdf(data, "blank.pdf")


def test_scanned_pdf_raises_no_text_error_mentioning_ocr(make_pdf: PdfFactory) -> None:
    data = make_pdf(["", ""], image_only_pages=(1, 2))

    with pytest.raises(NoExtractableTextError, match="OCR is not supported"):
        extract_pdf(data, "scan.pdf")
