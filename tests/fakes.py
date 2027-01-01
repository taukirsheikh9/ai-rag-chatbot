"""Offline test doubles for the embedding and chat models."""

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field


class KeywordEmbeddings(Embeddings):
    """Deterministic, offline bag-of-words embeddings.

    Texts that share (non-stopword) words get similar vectors, so retrieval
    ranking can be asserted without calling a real embedding API.
    """

    dimensions = 1024
    _stopwords = frozenset(
        "a an and are as at be by does for from how in is it of on or the to what with".split()
    )

    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token not in self._stopwords:
                bucket = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vector[bucket % self.dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            vector[-1], norm = 1.0, 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed(text)


class FakeChatModel(BaseChatModel):
    """Offline chat model that returns scripted responses and records its prompts.

    Supports ``with_structured_output`` through LangChain's standard
    tool-calling path, so the real output parsing is exercised.
    """

    responses: list[AIMessage] = Field(default_factory=list)
    error: Exception | None = None  # raised on every call when set
    prompts: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.prompts.append(list(messages))
        if self.error is not None:
            raise self.error
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def grounded_answer(answer: str, *, answer_found: bool = True) -> AIMessage:
    """A model response carrying a ``GroundedAnswer`` tool call."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "GroundedAnswer",
                "args": {"answer": answer, "answer_found": answer_found},
                "id": "call_1",
            }
        ],
    )
