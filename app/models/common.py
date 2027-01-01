"""Shared API schemas and field types."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

DOCUMENT_ID_PATTERN = r"^[0-9a-f]{16}$"
CONVERSATION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"

DocumentId = Annotated[
    str,
    StringConstraints(pattern=DOCUMENT_ID_PATTERN),
    Field(description="Document id returned by the upload endpoint.", examples=["3f2a9c4e1b7d8a60"]),
]
ConversationId = Annotated[
    str,
    StringConstraints(pattern=CONVERSATION_ID_PATTERN),
    Field(description="Conversation id (letters, digits, '-' or '_', at most 64 characters)."),
]


class ErrorDetail(BaseModel):
    code: str = Field(examples=["document_not_found"])
    message: str = Field(examples=["Document '3f2a9c4e1b7d8a60' was not found."])
    details: list[dict[str, object]] | None = None


class ErrorResponse(BaseModel):
    """Body of every error response."""

    error: ErrorDetail
