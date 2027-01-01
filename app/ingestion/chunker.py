"""Split extracted documents into retrievable, metadata-rich chunks."""

import logging
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.pdf_extractor import ExtractedDocument

logger = logging.getLogger(__name__)

# Prefer paragraph, then line, then sentence, then word boundaries.
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A piece of a document small enough to embed and retrieve."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int  # position of the chunk within the whole document
    text: str

    @property
    def metadata(self) -> dict[str, str | int]:
        """Flat metadata suitable for storage alongside the vector."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
        }


def make_chunk_id(document_id: str, page_number: int, chunk_index: int) -> str:
    """Build a deterministic, human-readable chunk identifier."""
    return f"{document_id}-p{page_number}-c{chunk_index}"


def chunk_document(
    document: ExtractedDocument, *, chunk_size: int, chunk_overlap: int
) -> list[DocumentChunk]:
    """Split a document into overlapping chunks, one page at a time.

    Chunking per page guarantees every chunk maps to exactly one page number,
    which keeps source citations precise. The trade-off is that a passage
    spanning a page break is split across two chunks.

    Args:
        document: The extracted document.
        chunk_size: Maximum chunk length in characters.
        chunk_overlap: Characters shared between consecutive chunks on a page.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_SEPARATORS,
        keep_separator="end",
    )

    chunks: list[DocumentChunk] = []
    for page in document.pages:
        for text in splitter.split_text(page.text):
            chunk_index = len(chunks)
            chunks.append(
                DocumentChunk(
                    chunk_id=make_chunk_id(
                        document.document_id, page.page_number, chunk_index
                    ),
                    document_id=document.document_id,
                    filename=document.filename,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=text,
                )
            )

    logger.info(
        "Chunked document",
        extra={
            "document_id": document.document_id,
            "chunk_count": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
    )
    return chunks
