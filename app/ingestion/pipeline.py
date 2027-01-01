"""High-level ingestion pipeline: PDF bytes -> extracted text -> chunks -> vector store."""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from app.core.config import Settings
from app.ingestion.chunker import DocumentChunk, chunk_document
from app.ingestion.pdf_extractor import ExtractedDocument, extract_pdf
from app.retrieval.vector_store import StoredDocument, VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProcessedDocument:
    """Result of running a PDF through extraction and chunking."""

    document: ExtractedDocument
    chunks: list[DocumentChunk]


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Result of ingesting a PDF into the vector store."""

    document: StoredDocument
    empty_pages: tuple[int, ...]  # pages without extractable text


def process_pdf(data: bytes, filename: str, settings: Settings) -> ProcessedDocument:
    """Extract and chunk a PDF using the configured chunking parameters.

    This is CPU-bound and synchronous; async callers should run it in a
    worker thread.

    Raises:
        InvalidDocumentError: The file is not a readable PDF.
        NoExtractableTextError: The PDF contains no extractable text.
    """
    document = extract_pdf(data, filename)
    chunks = chunk_document(
        document,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return ProcessedDocument(document=document, chunks=chunks)


def ingest_pdf(
    data: bytes, filename: str, settings: Settings, vector_store: VectorStore
) -> IngestionResult:
    """Extract, chunk, embed and store a PDF, replacing any previous copy of it.

    Synchronous (CPU work plus embedding API calls); async callers should run
    it in a worker thread.

    Raises:
        InvalidDocumentError: The file is not a readable PDF.
        NoExtractableTextError: The PDF contains no extractable text.
        EmbeddingError: The chunks could not be embedded.
        VectorStoreError: The chunks could not be stored.
    """
    processed = process_pdf(data, filename, settings)
    document = processed.document
    uploaded_at = datetime.now(UTC).isoformat(timespec="seconds")
    chunk_count = vector_store.add_chunks(
        processed.chunks,
        document_metadata={"page_count": document.page_count, "uploaded_at": uploaded_at},
    )
    logger.info(
        "Document ingested",
        extra={
            "document_id": document.document_id,
            "pdf_filename": document.filename,
            "chunk_count": chunk_count,
        },
    )
    return IngestionResult(
        document=StoredDocument(
            document_id=document.document_id,
            filename=document.filename,
            page_count=document.page_count,
            chunk_count=chunk_count,
            uploaded_at=uploaded_at,
        ),
        empty_pages=document.empty_pages,
    )
