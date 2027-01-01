"""Tests for grounded answer generation with citations."""

import pytest
from langchain_core.messages import AIMessage

from app.core.exceptions import LLMError
from app.ingestion.chunker import DocumentChunk, make_chunk_id
from app.rag.service import NOT_FOUND, RagService
from app.retrieval.vector_store import VectorStore
from tests.fakes import FakeChatModel, grounded_answer


def _chunk(text: str, document_id: str, page: int, index: int) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=make_chunk_id(document_id, page, index),
        document_id=document_id,
        filename=f"{document_id}.pdf",
        page_number=page,
        chunk_index=index,
        text=text,
    )


WARRANTY = _chunk("The warranty covers manufacturing defects for two years.", "manual", 3, 0)
RETURNS = _chunk("Returns are accepted within thirty days with a receipt.", "manual", 5, 1)
REFURBISHED = _chunk("The warranty for refurbished devices lasts six months.", "policy", 1, 0)

WARRANTY_QUESTION = "How long is the warranty for manufacturing defects?"


@pytest.fixture
def store(vector_store: VectorStore) -> VectorStore:
    vector_store.add_chunks([WARRANTY, RETURNS])
    vector_store.add_chunks([REFURBISHED])
    return vector_store


def _service(
    store: VectorStore,
    *responses: AIMessage,
    top_k: int = 4,
    min_score: float = 0.1,
    error: Exception | None = None,
) -> tuple[RagService, FakeChatModel]:
    llm = FakeChatModel(responses=list(responses), error=error)
    return RagService(store, llm, top_k=top_k, min_score=min_score), llm


def _source_files(llm: FakeChatModel) -> list[str]:
    system_prompt = llm.prompts[0][0].text
    return [part.split('"')[0] for part in system_prompt.split('file="')[1:]]


def test_answer_cites_the_supporting_source(store: VectorStore) -> None:
    service, _ = _service(store, grounded_answer("Defects are covered for two years [1]."))

    result = service.answer(WARRANTY_QUESTION)

    assert result.answer_found is True
    assert result.answer == "Defects are covered for two years [1]."
    [citation] = result.citations
    assert citation.source_number == 1
    assert (citation.filename, citation.page_number) == ("manual.pdf", 3)
    assert citation.chunk_id == WARRANTY.chunk_id
    assert citation.document_id == "manual"
    assert citation.excerpt == WARRANTY.text
    assert 0 < citation.score <= 1


def test_prompt_contains_numbered_sources_and_the_question(store: VectorStore) -> None:
    service, llm = _service(store, grounded_answer("Two years [1]."))

    service.answer(WARRANTY_QUESTION)

    [[system, human]] = llm.prompts
    assert '<source id="1" file="manual.pdf" page="3">' in system.text
    assert WARRANTY.text in system.text
    assert human.text == WARRANTY_QUESTION


def test_citation_numbers_map_to_retrieval_rank(store: VectorStore) -> None:
    service, _ = _service(store, grounded_answer("Two years [2]. Six months [1, 2]."))
    ranked = service.retrieve("warranty")

    result = service.answer("warranty")

    assert [c.source_number for c in result.citations] == [1, 2]
    assert [c.chunk_id for c in result.citations] == [r.chunk.chunk_id for r in ranked[:2]]


def test_hallucinated_citation_numbers_are_removed(store: VectorStore) -> None:
    service, _ = _service(
        store, grounded_answer("Two years [1][7]. Six months [9]."), top_k=2
    )

    result = service.answer("warranty")

    assert result.answer == "Two years [1]. Six months."
    assert [c.source_number for c in result.citations] == [1]


def test_irrelevant_question_returns_not_found_without_calling_the_model(
    store: VectorStore,
) -> None:
    service, llm = _service(store)

    result = service.answer("quantum chromodynamics lattice")

    assert result == NOT_FOUND
    assert llm.prompts == []


def test_empty_store_returns_not_found(vector_store: VectorStore) -> None:
    service, llm = _service(vector_store)

    assert service.answer("warranty") == NOT_FOUND
    assert llm.prompts == []


def test_model_reporting_no_answer_returns_standard_not_found(store: VectorStore) -> None:
    service, _ = _service(
        store, grounded_answer("The documents do not say.", answer_found=False)
    )

    result = service.answer("Does the warranty cover water damage?")

    assert result == NOT_FOUND
    assert result.answer_found is False
    assert result.citations == ()


def test_document_filter_limits_sources(store: VectorStore) -> None:
    service, llm = _service(store, grounded_answer("Six months [1]."))

    result = service.answer("warranty", document_ids=["policy"])

    assert _source_files(llm) == ["policy.pdf"]
    assert [c.filename for c in result.citations] == ["policy.pdf"]


def test_top_k_limits_sources(store: VectorStore) -> None:
    service, llm = _service(store, grounded_answer("Two years [1]."), top_k=1)

    service.answer("warranty")

    assert len(_source_files(llm)) == 1


def test_min_score_zero_sends_all_top_k_sources_to_the_model(store: VectorStore) -> None:
    service, llm = _service(
        store, grounded_answer("Not covered.", answer_found=False), min_score=0.0
    )

    service.answer("quantum chromodynamics lattice")

    assert len(_source_files(llm)) == 3


def test_long_chunks_are_shortened_to_an_excerpt(vector_store: VectorStore) -> None:
    long_chunk = _chunk("warranty " + "details " * 100, "long", 1, 0)
    vector_store.add_chunks([long_chunk])
    service, _ = _service(vector_store, grounded_answer("See the details [1]."))

    [citation] = service.answer("warranty details").citations

    assert len(citation.excerpt) <= 300
    assert citation.excerpt.endswith("…")


@pytest.mark.parametrize(
    "response",
    [
        AIMessage(content="Plain text without the required structure."),
        AIMessage(
            content="",
            tool_calls=[{"name": "GroundedAnswer", "args": {"answer": "x"}, "id": "1"}],
        ),
        grounded_answer("   "),
    ],
    ids=["no-structured-output", "invalid-schema", "empty-answer"],
)
def test_unusable_model_responses_raise_llm_error(
    store: VectorStore, response: AIMessage
) -> None:
    service, _ = _service(store, response)

    with pytest.raises(LLMError, match="language model"):
        service.answer(WARRANTY_QUESTION)


def test_model_provider_errors_raise_llm_error(store: VectorStore) -> None:
    service, _ = _service(store, error=RuntimeError("rate limited"))

    with pytest.raises(LLMError, match="failed to generate"):
        service.answer(WARRANTY_QUESTION)
