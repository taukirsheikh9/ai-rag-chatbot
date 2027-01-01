"""Grounded question answering over the stored documents."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.core.exceptions import LLMError
from app.rag.citations import resolve_citations
from app.rag.prompts import ANSWER_PROMPT, format_sources
from app.retrieval.vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = (
    "I couldn't find information about this in the uploaded documents."
)
_EXCERPT_LENGTH = 300


class GroundedAnswer(BaseModel):
    """Structured response the chat model must return."""

    answer: str = Field(
        description="Answer to the question, citing sources inline as [n]."
    )
    answer_found: bool = Field(
        description=(
            "True if the sources contain information that answers the question, "
            "fully or partially; false otherwise."
        )
    )


@dataclass(frozen=True, slots=True)
class Citation:
    """A source passage that supports part of an answer."""

    source_number: int  # the [n] marker used in the answer text
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    score: float
    excerpt: str


@dataclass(frozen=True, slots=True)
class RagAnswer:
    """The final answer returned to callers."""

    answer: str
    answer_found: bool
    citations: tuple[Citation, ...]


NOT_FOUND = RagAnswer(answer=NOT_FOUND_ANSWER, answer_found=False, citations=())


class RagService:
    """Answers questions using only content retrieved from the vector store."""

    def __init__(
        self,
        vector_store: VectorStore,
        llm: BaseChatModel,
        *,
        top_k: int,
        min_score: float,
    ) -> None:
        self._vector_store = vector_store
        self._chain = ANSWER_PROMPT | llm.with_structured_output(GroundedAnswer)
        self._top_k = top_k
        self._min_score = min_score

    def answer(
        self, question: str, *, document_ids: Sequence[str] | None = None
    ) -> RagAnswer:
        """Retrieve relevant chunks and generate a cited answer.

        Raises:
            ValueError: ``question`` is blank.
            EmbeddingError: The query could not be embedded.
            VectorStoreError: The vector store could not be searched.
            LLMError: The chat model failed or returned an invalid response.
        """
        chunks = self.retrieve(question, document_ids=document_ids)
        return self.generate(question, chunks)

    def retrieve(
        self, question: str, *, document_ids: Sequence[str] | None = None
    ) -> list[RetrievedChunk]:
        """Return the chunks relevant to ``question``, most relevant first."""
        return self._vector_store.search(
            question,
            top_k=self._top_k,
            document_ids=document_ids,
            min_score=self._min_score or None,
        )

    def generate(self, question: str, chunks: Sequence[RetrievedChunk]) -> RagAnswer:
        """Answer ``question`` from ``chunks`` only.

        Returns the standard "not found" answer, without calling the model,
        when there are no relevant chunks.
        """
        if not chunks:
            logger.info("No relevant chunks found; skipping generation")
            return NOT_FOUND

        try:
            result = self._chain.invoke(
                {"sources": format_sources(chunks), "question": question}
            )
        except Exception as exc:  # provider SDKs and parsers raise many types
            logger.exception("Answer generation failed")
            raise LLMError("The language model failed to generate an answer.") from exc

        if not isinstance(result, GroundedAnswer) or not result.answer.strip():
            logger.error("Chat model returned an unusable response")
            raise LLMError("The language model returned an invalid response.")

        if not result.answer_found:
            logger.info("Model reported that the sources do not answer the question")
            return NOT_FOUND

        text, cited = resolve_citations(result.answer.strip(), len(chunks))
        if not cited:
            logger.warning("Answer does not cite any source")
        citations = tuple(_to_citation(number, chunks[number - 1]) for number in cited)
        logger.info(
            "Answer generated",
            extra={"source_count": len(chunks), "citation_count": len(citations)},
        )
        return RagAnswer(answer=text, answer_found=True, citations=citations)


def _to_citation(number: int, item: RetrievedChunk) -> Citation:
    chunk = item.chunk
    return Citation(
        source_number=number,
        document_id=chunk.document_id,
        filename=chunk.filename,
        page_number=chunk.page_number,
        chunk_id=chunk.chunk_id,
        score=item.score,
        excerpt=_excerpt(chunk.text),
    )


def _excerpt(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) <= _EXCERPT_LENGTH:
        return flat
    return flat[: _EXCERPT_LENGTH - 1].rstrip() + "…"
