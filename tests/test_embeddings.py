"""Tests for the embedding model factory."""

import pytest
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.retrieval.embeddings import create_embeddings


def test_create_embeddings_requires_api_key(settings: Settings) -> None:
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        create_embeddings(settings)


def test_create_embeddings_uses_configured_model_and_limits() -> None:
    configured = Settings(
        _env_file=None,
        openai_api_key="sk-test",
        openai_embedding_model="text-embedding-3-large",
        openai_timeout_seconds=12.5,
        openai_max_retries=4,
    )

    embeddings = create_embeddings(configured)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.model == "text-embedding-3-large"
    assert embeddings.request_timeout == 12.5
    assert embeddings.max_retries == 4
    assert embeddings.check_embedding_ctx_length is False
    assert isinstance(embeddings.openai_api_key, SecretStr)
    assert embeddings.openai_api_key.get_secret_value() == "sk-test"
