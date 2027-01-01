"""Chat model factory."""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.core.config import Settings


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Create the OpenAI chat model configured in ``settings``.

    Raises:
        ConfigurationError: ``OPENAI_API_KEY`` is not set.
    """
    return ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=SecretStr(settings.require_openai_api_key()),
        temperature=settings.llm_temperature,
        timeout=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
    )
