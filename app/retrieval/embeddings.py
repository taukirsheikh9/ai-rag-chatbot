"""Embedding model factory."""

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from app.core.config import Settings


def create_embeddings(settings: Settings) -> Embeddings:
    """Create the OpenAI embedding client configured in ``settings``.

    Raises:
        ConfigurationError: ``OPENAI_API_KEY`` is not set.
    """
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=SecretStr(settings.require_openai_api_key()),
        timeout=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
        # Chunks are far below the model's token limit, so skip tiktoken-based
        # length checks (which would download tokenizer files at runtime).
        check_embedding_ctx_length=False,
    )
