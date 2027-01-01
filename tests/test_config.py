"""Tests for centralized configuration."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import ConfigurationError


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL_TOP_K", "7")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-test")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "5")

    settings = Settings(_env_file=None)

    assert settings.retrieval_top_k == 7
    assert settings.openai_chat_model == "gpt-test"
    assert settings.max_upload_size_bytes == 5 * 1024 * 1024


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP must be smaller"):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


@pytest.mark.parametrize("top_k", [0, 51])
def test_retrieval_top_k_is_bounded(top_k: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_top_k=top_k)


@pytest.mark.parametrize("min_score", [-0.1, 1.1])
def test_retrieval_min_score_is_bounded(min_score: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_min_score=min_score)


def test_invalid_log_level_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="VERBOSE")


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_openai_key_raises_clear_error(key: str | None) -> None:
    settings = Settings(_env_file=None, openai_api_key=key)

    assert settings.openai_configured is False
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY is not set"):
        settings.require_openai_api_key()


def test_openai_key_is_returned_and_not_leaked_in_repr() -> None:
    settings = Settings(_env_file=None, openai_api_key="sk-test-secret")

    assert settings.openai_configured is True
    assert settings.require_openai_api_key() == "sk-test-secret"
    assert "sk-test-secret" not in repr(settings)
