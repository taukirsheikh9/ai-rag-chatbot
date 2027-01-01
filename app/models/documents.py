"""Schemas for the document endpoints."""

from datetime import datetime

from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    """A document stored in the knowledge base."""

    document_id: str = Field(description="Stable id derived from the file content.")
    filename: str
    page_count: int
    chunk_count: int
    uploaded_at: datetime


class DocumentUploadResponse(DocumentResponse):
    """Result of uploading a document."""

    empty_pages: list[int] = Field(
        description="Pages without extractable text (for example scanned images)."
    )


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int
