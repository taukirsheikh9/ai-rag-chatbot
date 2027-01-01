"""Tests for the end-to-end ingestion pipeline (PDF bytes -> chunks)."""

import pytest

from app.core.config import Settings
from app.core.exceptions import InvalidDocumentError, NoExtractableTextError
from app.ingestion.pipeline import process_pdf
from tests.conftest import PdfFactory


def test_process_pdf_produces_chunks_attributed_to_the_right_pages(
    make_pdf: PdfFactory, settings: Settings
) -> None:
    data = make_pdf(
        [
            "The warranty period is two years from the date of purchase.",
            "",
            "Returns are accepted within thirty days with a receipt.",
        ]
    )

    result = process_pdf(data, "policy.pdf", settings)

    assert result.document.page_count == 3
    assert result.document.empty_pages == (2,)
    pages_by_text = {chunk.text: chunk.page_number for chunk in result.chunks}
    assert pages_by_text == {
        "The warranty period is two years from the date of purchase.": 1,
        "Returns are accepted within thirty days with a receipt.": 3,
    }
    assert all(chunk.filename == "policy.pdf" for chunk in result.chunks)
    assert all(
        chunk.document_id == result.document.document_id for chunk in result.chunks
    )


def test_process_pdf_applies_configured_chunk_size(
    make_pdf: PdfFactory, settings: Settings
) -> None:
    sentence = "Retrieval augmented generation grounds answers in documents. "
    data = make_pdf([sentence * 12])
    small = settings.model_copy(update={"chunk_size": 120, "chunk_overlap": 20})

    result = process_pdf(data, "long.pdf", small)

    assert len(result.chunks) > 1
    assert all(len(chunk.text) <= 120 for chunk in result.chunks)


def test_process_pdf_propagates_ingestion_errors(
    make_pdf: PdfFactory, settings: Settings
) -> None:
    with pytest.raises(InvalidDocumentError):
        process_pdf(b"not a pdf", "fake.pdf", settings)
    with pytest.raises(NoExtractableTextError):
        process_pdf(make_pdf([""]), "blank.pdf", settings)
