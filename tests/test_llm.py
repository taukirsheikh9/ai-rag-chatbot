"""Tests for the chat model factory."""

import pytest
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.rag.llm import create_chat_model


def test_create_chat_model_requires_api_key(settings: Settings) -> None:
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        create_chat_model(settings)


def test_create_chat_model_uses_configured_model_and_limits() -> None:
    configured = Settings(
        _env_file=None,
        openai_api_key="sk-test",
        openai_chat_model="gpt-test",
        llm_temperature=0.3,
        openai_timeout_seconds=9.0,
        openai_max_retries=1,
    )

    llm = create_chat_model(configured)

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "gpt-test"
    assert llm.temperature == 0.3
    assert llm.request_timeout == 9.0
    assert llm.max_retries == 1
    assert isinstance(llm.openai_api_key, SecretStr)
    assert llm.openai_api_key.get_secret_value() == "sk-test"
