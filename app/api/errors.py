"""Exception handlers that give every error response the same JSON shape.

All errors are returned as::

    {"error": {"code": "document_not_found", "message": "...", "details": null}}
"""

import logging
from http import HTTPStatus
from typing import cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import (
    AppError,
    ConfigurationError,
    DocumentNotFoundError,
    DocumentProcessingError,
    EmbeddingError,
    FileTooLargeError,
    InvalidDocumentError,
    LLMError,
    NoExtractableTextError,
    UnsupportedFileTypeError,
    VectorStoreError,
)
from app.models.common import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)

# Looked up along the exception's MRO, so the most specific match wins.
_APP_ERRORS: dict[type[AppError], tuple[int, str]] = {
    UnsupportedFileTypeError: (415, "unsupported_file_type"),
    InvalidDocumentError: (422, "invalid_document"),
    NoExtractableTextError: (422, "no_extractable_text"),
    FileTooLargeError: (413, "file_too_large"),
    DocumentProcessingError: (422, "document_processing_failed"),
    DocumentNotFoundError: (404, "document_not_found"),
    ConfigurationError: (503, "service_not_configured"),
    EmbeddingError: (502, "embedding_failed"),
    LLMError: (502, "llm_failed"),
    VectorStoreError: (503, "vector_store_unavailable"),
}


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[dict[str, object]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, details=details))
    return JSONResponse(body.model_dump(mode="json"), status_code=status_code, headers=headers)


async def _handle_app_error(request: Request, exc: Exception) -> JSONResponse:
    status_code, code = next(
        (_APP_ERRORS[cls] for cls in type(exc).__mro__ if cls in _APP_ERRORS),
        (500, "internal_error"),
    )
    if status_code >= 500:
        logger.warning(
            "Request failed",
            extra={"path": request.url.path, "error_code": code},
            exc_info=exc,
        )
    return error_response(status_code, code, str(exc))


async def _handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    errors = cast(RequestValidationError, exc).errors()
    # Echo only where and why validation failed, never the submitted input.
    details: list[dict[str, object]] = [
        {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
        for error in errors
    ]
    return error_response(
        422, "validation_error", "The request is invalid.", details=details
    )


async def _handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    http_exc = cast(StarletteHTTPException, exc)
    try:
        phrase = HTTPStatus(http_exc.status_code).phrase
    except ValueError:
        phrase = "HTTP error"
    message = http_exc.detail if isinstance(http_exc.detail, str) else phrase
    code = phrase.lower().replace(" ", "_").replace("-", "_")
    return error_response(http_exc.status_code, code, message, headers=http_exc.headers)


async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Unhandled error", extra={"path": request.url.path}, exc_info=exc
    )
    return error_response(500, "internal_error", "An unexpected error occurred.")


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _handle_app_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(Exception, _handle_unexpected_error)
