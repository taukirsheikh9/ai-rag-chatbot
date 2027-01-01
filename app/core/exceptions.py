"""Application-specific exception hierarchy.

Domain modules raise these exceptions; the API layer translates them into
HTTP responses. Keeping them in one place avoids coupling business logic to
FastAPI.
"""


class AppError(Exception):
    """Base class for all expected, user-facing application errors."""


class ConfigurationError(AppError):
    """A required configuration value is missing or invalid."""


class DocumentProcessingError(AppError):
    """Base class for errors raised while ingesting a document."""


class InvalidDocumentError(DocumentProcessingError):
    """The uploaded file is not a readable PDF (malformed, encrypted, not a PDF)."""


class UnsupportedFileTypeError(InvalidDocumentError):
    """The uploaded file is not a PDF at all."""


class FileTooLargeError(DocumentProcessingError):
    """The uploaded file exceeds the configured size limit."""


class NoExtractableTextError(DocumentProcessingError):
    """The PDF contains no extractable text (e.g. empty or scanned/image-only)."""


class DocumentNotFoundError(AppError):
    """No stored document has the requested id."""


class EmbeddingError(AppError):
    """The embedding provider failed to embed documents or a query."""


class VectorStoreError(AppError):
    """The vector database failed to read or write data."""


class LLMError(AppError):
    """The chat model failed or returned an unusable response."""
