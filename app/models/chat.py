"""Schemas for the chat endpoints."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.models.common import ConversationId, DocumentId

MAX_QUESTION_LENGTH = 2000


class ChatRequest(BaseModel):
    """A question, optionally continuing a conversation."""

    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH),
    ] = Field(examples=["What does the warranty cover?"])
    conversation_id: ConversationId | None = Field(
        default=None,
        description="Omit to start a new conversation; reuse the returned id for follow-ups.",
    )
    document_ids: list[DocumentId] | None = Field(
        default=None,
        min_length=1,
        max_length=50,
        description="Only search these documents. Omit to search all documents.",
    )


class CitationResponse(BaseModel):
    """A source passage supporting the answer."""

    source_number: int = Field(description="Matches the [n] marker in the answer.")
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    score: float = Field(description="Cosine similarity to the question (0-1).")
    excerpt: str


class ChatResponse(BaseModel):
    """An answer grounded in the uploaded documents."""

    conversation_id: str
    answer: str
    answer_found: bool = Field(
        description="False when the documents do not contain the answer."
    )
    standalone_question: str = Field(
        description="The question as used for retrieval (follow-ups are rewritten)."
    )
    citations: list[CitationResponse]
