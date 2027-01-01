"""Chat endpoints: ask questions about the uploaded documents."""

from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Path, Response, status

from app.api.dependencies import ServicesDep
from app.models.chat import ChatRequest, ChatResponse, CitationResponse
from app.models.common import CONVERSATION_ID_PATTERN, ErrorResponse

router = APIRouter(tags=["chat"])

_CHAT_ERRORS: dict[int | str, dict[str, Any]] = {
    status.HTTP_502_BAD_GATEWAY: {
        "model": ErrorResponse,
        "description": "The language model or embedding provider failed.",
    },
    status.HTTP_503_SERVICE_UNAVAILABLE: {
        "model": ErrorResponse,
        "description": "OpenAI is not configured or the vector store is unavailable.",
    },
}


@router.post("/chat", response_model=ChatResponse, summary="Ask a question", responses=_CHAT_ERRORS)
def chat(request: ChatRequest, services: ServicesDep) -> ChatResponse:
    """Answer a question using only the uploaded documents, with citations.

    Pass the returned ``conversation_id`` with the next request to ask
    follow-up questions ("what about the second option?").
    """
    conversation_id = request.conversation_id or uuid4().hex
    turn = services.conversations.ask(
        conversation_id, request.question, document_ids=request.document_ids
    )
    return ChatResponse(
        conversation_id=conversation_id,
        answer=turn.answer.answer,
        answer_found=turn.answer.answer_found,
        standalone_question=turn.standalone_question,
        citations=[
            CitationResponse.model_validate(citation, from_attributes=True)
            for citation in turn.answer.citations
        ],
    )


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Reset a conversation",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: _CHAT_ERRORS[status.HTTP_503_SERVICE_UNAVAILABLE]},
)
def delete_conversation(
    conversation_id: Annotated[str, Path(pattern=CONVERSATION_ID_PATTERN)],
    services: ServicesDep,
) -> None:
    """Forget a conversation's history. Succeeds even if the id is unknown."""
    services.conversations.reset(conversation_id)
