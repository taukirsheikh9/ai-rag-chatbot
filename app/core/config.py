"""Centralized application configuration.

All runtime configuration is loaded from environment variables (and an
optional ``.env`` file) into a single validated :class:`Settings` object.
Other modules must obtain configuration through :func:`get_settings` (or the
FastAPI dependency built on top of it) rather than reading ``os.environ``.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import ConfigurationError


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application -----------------------------------------------------
    app_name: str = "AI RAG Chatbot"
    environment: Literal["development", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"
    api_prefix: str = "/api/v1"

    # --- OpenAI ----------------------------------------------------------
    # Optional at startup so the service (and health check) can run without
    # a key; components that call OpenAI must use ``require_openai_api_key``.
    openai_api_key: SecretStr | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    openai_timeout_seconds: float = Field(default=30.0, gt=0)
    openai_max_retries: int = Field(default=2, ge=0, le=10)

    # --- Ingestion -------------------------------------------------------
    max_upload_size_mb: int = Field(default=20, gt=0, le=200)
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # --- Vector store / retrieval ---------------------------------------
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "documents"
    retrieval_top_k: int = Field(default=4, ge=1, le=50)
    # Chunks with a lower cosine similarity are treated as irrelevant. If no
    # chunk passes, the chatbot answers "not found" without calling the LLM.
    # The right value depends on the embedding model; 0 disables the filter.
    retrieval_min_score: float = Field(default=0.25, ge=0.0, le=1.0)

    # --- Conversation ----------------------------------------------------
    # Previous question/answer pairs kept per conversation and used to
    # interpret follow-up questions.
    conversation_max_turns: int = Field(default=5, ge=1, le=50)

    @model_validator(mode="after")
    def _validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE "
                f"(got overlap={self.chunk_overlap}, size={self.chunk_size})."
            )
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum accepted upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def openai_configured(self) -> bool:
        """Whether a non-empty OpenAI API key is available."""
        try:
            self.require_openai_api_key()
        except ConfigurationError:
            return False
        return True

    def require_openai_api_key(self) -> str:
        """Return the OpenAI API key or raise a clear configuration error.

        Raises:
            ConfigurationError: If ``OPENAI_API_KEY`` is not set.
        """
        key = self.openai_api_key.get_secret_value().strip() if self.openai_api_key else ""
        if not key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not set. Add it to your environment or .env file."
            )
        return key


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()
