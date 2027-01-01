"""Application services and the FastAPI dependencies that provide them."""

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError
from app.rag.conversation import ConversationService
from app.rag.llm import create_chat_model
from app.rag.service import RagService
from app.retrieval.embeddings import create_embeddings
from app.retrieval.vector_store import VectorStore, create_chroma_client, create_vector_store


@dataclass(frozen=True, slots=True)
class Services:
    """Long-lived services shared by all requests."""

    vector_store: VectorStore
    conversations: ConversationService


def build_services(settings: Settings) -> Services:
    """Create the production services from settings.

    Raises:
        ConfigurationError: OpenAI is not configured, or the vector store was
            built with a different embedding model.
        VectorStoreError: ChromaDB could not be opened.
    """
    llm = create_chat_model(settings)
    vector_store = create_vector_store(
        settings, create_embeddings(settings), create_chroma_client(settings)
    )
    rag = RagService(
        vector_store,
        llm,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )
    conversations = ConversationService(rag, llm, max_turns=settings.conversation_max_turns)
    return Services(vector_store=vector_store, conversations=conversations)


def get_services(request: Request) -> Services:
    """Return the application services, or fail with 503 if they are unavailable."""
    services: Services | None = getattr(request.app.state, "services", None)
    if services is None:
        raise ConfigurationError(
            "Document ingestion and chat are unavailable: OPENAI_API_KEY is not configured."
        )
    return services


SettingsDep = Annotated[Settings, Depends(get_settings)]
ServicesDep = Annotated[Services, Depends(get_services)]
