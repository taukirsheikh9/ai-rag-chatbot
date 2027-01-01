"""PDF text extraction using PyMuPDF."""

import hashlib
import logging
import re
from dataclasses import dataclass

import pymupdf

from app.core.exceptions import (
    InvalidDocumentError,
    NoExtractableTextError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

# MuPDF prints low-level parser errors straight to stderr. We surface failures
# through our own exceptions and structured logs instead.
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

# Note: pymupdf.TEXT_DEHYPHENATE has no effect on plain "text" output in
# PyMuPDF 1.28, so de-hyphenation is done explicitly in ``clean_text``.
_TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT

# The PDF spec allows the "%PDF-" header to appear within the first 1 KiB.
_PDF_MAGIC = b"%PDF-"
_HEADER_SEARCH_BYTES = 1024

_HORIZONTAL_WHITESPACE = re.compile(r"[ \t\f\v\u00a0]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")
# A word broken across lines: "pipe-\nline" -> "pipeline". Requiring a
# lowercase continuation avoids joining e.g. "COVID-\n19".
_LINE_BREAK_HYPHEN = re.compile(r"(\w)-\n([a-z])")


@dataclass(frozen=True, slots=True)
class PageText:
    """Cleaned text of a single PDF page."""

    page_number: int  # 1-based, as shown to users
    text: str


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Text extracted from a PDF, page by page."""

    document_id: str
    filename: str
    page_count: int
    pages: tuple[PageText, ...]  # only pages that contain text
    empty_pages: tuple[int, ...]  # 1-based numbers of pages without text


def compute_document_id(data: bytes) -> str:
    """Return a stable identifier derived from the file content.

    Identical files always map to the same ID, which makes re-ingestion
    idempotent and lets callers detect duplicate uploads.
    """
    return hashlib.sha256(data).hexdigest()[:16]


def clean_text(text: str) -> str:
    """Normalize whitespace and re-join hyphenated words, keeping paragraphs."""
    text = text.replace("\x00", "")
    text = _HORIZONTAL_WHITESPACE.sub(" ", text)
    lines = (line.strip() for line in text.splitlines())
    text = "\n".join(lines)
    text = _LINE_BREAK_HYPHEN.sub(r"\1\2", text)
    text = _EXCESS_NEWLINES.sub("\n\n", text)
    return text.strip()


def extract_pdf(data: bytes, filename: str) -> ExtractedDocument:
    """Extract per-page text from an in-memory PDF.

    Args:
        data: Raw PDF bytes.
        filename: Original filename, kept for source attribution.

    Raises:
        InvalidDocumentError: The data is not a readable, unencrypted PDF.
        NoExtractableTextError: The PDF has no extractable text, which
            usually means it is empty or consists of scanned images.
    """
    if not data:
        raise InvalidDocumentError(f"'{filename}' is empty.")
    if _PDF_MAGIC not in data[:_HEADER_SEARCH_BYTES]:
        raise UnsupportedFileTypeError(f"'{filename}' is not a PDF file.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except RuntimeError as exc:  # pymupdf.FileDataError subclasses RuntimeError
        raise InvalidDocumentError(
            f"'{filename}' is corrupted or not a valid PDF."
        ) from exc

    with doc:
        if doc.needs_pass:
            raise InvalidDocumentError(
                f"'{filename}' is password-protected and cannot be processed."
            )
        if doc.page_count == 0:
            raise InvalidDocumentError(f"'{filename}' contains no pages.")

        pages: list[PageText] = []
        empty_pages: list[int] = []
        for index, page in enumerate(doc):
            page_number = index + 1
            try:
                text = clean_text(page.get_text("text", flags=_TEXT_FLAGS))
            except RuntimeError:
                logger.warning(
                    "Failed to extract text from page",
                    extra={"pdf_filename": filename, "page_number": page_number},
                )
                text = ""
            if text:
                pages.append(PageText(page_number=page_number, text=text))
            else:
                empty_pages.append(page_number)
        page_count = doc.page_count

    if not pages:
        raise NoExtractableTextError(
            f"No extractable text found in '{filename}'. The PDF may be empty or "
            "contain only scanned images; OCR is not supported."
        )

    document = ExtractedDocument(
        document_id=compute_document_id(data),
        filename=filename,
        page_count=page_count,
        pages=tuple(pages),
        empty_pages=tuple(empty_pages),
    )
    logger.info(
        "Extracted text from PDF",
        extra={
            "document_id": document.document_id,
            "pdf_filename": filename,
            "page_count": page_count,
            "pages_with_text": len(pages),
            "empty_pages": len(empty_pages),
        },
    )
    return document
