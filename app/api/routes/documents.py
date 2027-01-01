"""Document management endpoints: upload, list, inspect and delete PDFs."""

import re
from typing import Annotated, Any

from fastapi import APIRouter, File, Path, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.dependencies import ServicesDep, SettingsDep
from app.core.exceptions import DocumentNotFoundError, FileTooLargeError
from app.ingestion.pipeline import ingest_pdf
from app.models.common import DOCUMENT_ID_PATTERN, ErrorResponse
from app.models.documents import (
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.retrieval.vector_store import StoredDocument

router = APIRouter(prefix="/documents", tags=["documents"])

DocumentIdPath = Annotated[
    str, Path(pattern=DOCUMENT_ID_PATTERN, description="Document id returned by the upload.")
]

_SERVICE_ERRORS: dict[int | str, dict[str, Any]] = {
    status.HTTP_503_SERVICE_UNAVAILABLE: {
        "model": ErrorResponse,
        "description": "OpenAI is not configured or the vector store is unavailable.",
    },
}
_NOT_FOUND: dict[int | str, dict[str, Any]] = {
    status.HTTP_404_NOT_FOUND: {"model": ErrorResponse, "description": "Unknown document id."},
}

_DEFAULT_FILENAME = "document.pdf"
_MAX_FILENAME_LENGTH = 255
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentUploadResponse,
    summary="Upload a PDF",
    responses={
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "model": ErrorResponse,
            "description": "The file exceeds MAX_UPLOAD_SIZE_MB.",
        },
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {
            "model": ErrorResponse,
            "description": "The file is not a PDF.",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "model": ErrorResponse,
            "description": "The PDF is unreadable, encrypted or has no extractable text.",
        },
        status.HTTP_502_BAD_GATEWAY: {
            "model": ErrorResponse,
            "description": "The embedding provider failed.",
        },
        **_SERVICE_ERRORS,
    },
)
async def upload_document(
    file: Annotated[UploadFile, File(description="The PDF to add to the knowledge base.")],
    settings: SettingsDep,
    services: ServicesDep,
) -> DocumentUploadResponse:
    """Extract, chunk and index a PDF so it can be searched in chat.

    Uploading the same file again replaces its previous chunks.
    """
    filename = _sanitize_filename(file.filename)
    limit = settings.max_upload_size_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise FileTooLargeError(
            f"'{filename}' exceeds the maximum upload size of {settings.max_upload_size_mb} MB."
        )

    result = await run_in_threadpool(ingest_pdf, data, filename, settings, services.vector_store)
    return DocumentUploadResponse(
        **_to_response(result.document).model_dump(),
        empty_pages=list(result.empty_pages),
    )


@router.get("", response_model=DocumentListResponse, summary="List documents", responses=_SERVICE_ERRORS)
def list_documents(services: ServicesDep) -> DocumentListResponse:
    """List all indexed documents, most recently uploaded first."""
    documents = [_to_response(d) for d in services.vector_store.list_documents()]
    return DocumentListResponse(documents=documents, total=len(documents))


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get a document",
    responses={**_NOT_FOUND, **_SERVICE_ERRORS},
)
def get_document(document_id: DocumentIdPath, services: ServicesDep) -> DocumentResponse:
    """Return the indexing status of one document."""
    document = services.vector_store.get_document(document_id)
    if document is None:
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
    return _to_response(document)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Delete a document",
    responses={**_NOT_FOUND, **_SERVICE_ERRORS},
)
def delete_document(document_id: DocumentIdPath, services: ServicesDep) -> None:
    """Remove a document and all of its chunks from the knowledge base."""
    if services.vector_store.delete_document(document_id) == 0:
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")


def _sanitize_filename(raw: str | None) -> str:
    """Reduce a client-supplied filename to a safe display name.

    The name is only stored as metadata (never used as a path), but path
    components and control characters are still stripped.
    """
    name = (raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = _CONTROL_CHARS.sub("", name).strip()
    if name in {"", ".", ".."}:
        return _DEFAULT_FILENAME
    return name[:_MAX_FILENAME_LENGTH]


def _to_response(document: StoredDocument) -> DocumentResponse:
    return DocumentResponse.model_validate(document, from_attributes=True)
