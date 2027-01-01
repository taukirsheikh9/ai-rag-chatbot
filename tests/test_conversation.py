"""Tests for multi-turn conversations (LangGraph orchestration)."""

import pytest
from langchain_core.messages import AIMessage

from app.core.exceptions import LLMError
from app.ingestion.chunker import DocumentChunk, make_chunk_id
from app.rag.conversation import ConversationService, create_checkpointer
from app.rag.service import NOT_FOUND, Citation, RagAnswer, RagService
from app.retrieval.vector_store import RetrievedChunk, VectorStore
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
REFURBISHED = _chunk("The warranty for refurbished devices lasts six months.", "policy", 1, 0)

Q1 = "How long is the warranty for manufacturing defects?"
A1 = "Two years [1]."
FOLLOW_UP = "And for refurbished ones?"
STANDALONE = "How long is the warranty for refurbished devices?"


class Harness:
    """A conversation service wired to offline fakes."""

    def __init__(self, store: VectorStore, *, max_turns: int = 5) -> None:
        self.answer_llm = FakeChatModel()
        self.condense_llm = FakeChatModel()
        rag = RagService(store, self.answer_llm, top_k=4, min_score=0.1)
        self.service = ConversationService(rag, self.condense_llm, max_turns=max_turns)

    def answers(self, *texts: str) -> None:
        self.answer_llm.responses.extend(grounded_answer(text) for text in texts)

    def rewrites(self, *texts: str) -> None:
        self.condense_llm.responses.extend(AIMessage(content=text) for text in texts)

    def condense_history(self, call: int = -1) -> list[str]:
        """Message texts sent as history in a condense call (excluding system/question)."""
        return [message.text for message in self.condense_llm.prompts[call][1:-1]]

    def answer_question(self, call: int = -1) -> str:
        return self.answer_llm.prompts[call][-1].text

    def answer_sources(self, call: int = -1) -> list[str]:
        system = self.answer_llm.prompts[call][0].text
        return [part.split('"')[0] for part in system.split('file="')[1:]]


@pytest.fixture
def store(vector_store: VectorStore) -> VectorStore:
    vector_store.add_chunks([WARRANTY])
    vector_store.add_chunks([REFURBISHED])
    return vector_store


@pytest.fixture
def harness(store: VectorStore) -> Harness:
    return Harness(store)


def test_first_question_is_answered_without_rewriting(harness: Harness) -> None:
    harness.answers(A1)

    turn = harness.service.ask("c1", Q1)

    assert turn.answer.answer == A1
    assert turn.answer.citations[0].filename == "manual.pdf"
    assert turn.standalone_question == Q1
    assert harness.condense_llm.prompts == []


def test_follow_up_is_rewritten_with_history_before_retrieval(harness: Harness) -> None:
    harness.answers(A1, "Six months [1].")
    harness.rewrites(STANDALONE)
    harness.service.ask("c1", Q1)

    turn = harness.service.ask("c1", FOLLOW_UP)

    assert harness.condense_history() == [Q1, A1]
    assert harness.condense_llm.prompts[-1][-1].text.endswith(FOLLOW_UP)
    assert turn.standalone_question == STANDALONE
    assert harness.answer_question() == STANDALONE
    assert harness.answer_sources()[0] == "policy.pdf"
    assert turn.answer.citations[0].filename == "policy.pdf"


def test_conversations_are_isolated(harness: Harness) -> None:
    harness.answers(A1, "Six months [1].")
    harness.service.ask("c1", Q1)

    harness.service.ask("c2", "How long is the warranty for refurbished devices?")

    assert harness.condense_llm.prompts == []


def test_history_is_limited_to_the_configured_number_of_turns(store: VectorStore) -> None:
    harness = Harness(store, max_turns=1)
    harness.answers("A [1].", "B [1].", "C [1].")
    harness.rewrites("warranty refurbished", "warranty defects")
    harness.service.ask("c1", "warranty first")
    harness.service.ask("c1", "warranty second")

    harness.service.ask("c1", "warranty third")

    assert harness.condense_history() == ["warranty second", "B [1]."]


def test_not_found_turn_is_answered_and_remembered(harness: Harness) -> None:
    harness.rewrites("What about the warranty for refurbished devices?")
    harness.answers("Six months [1].")

    first = harness.service.ask("c1", "quantum chromodynamics lattice")
    harness.service.ask("c1", "What about refurbished devices?")

    assert first.answer == NOT_FOUND
    assert harness.condense_history() == [
        "quantum chromodynamics lattice",
        NOT_FOUND.answer,
    ]
    assert len(harness.answer_llm.prompts) == 1


def test_document_filter_is_applied(harness: Harness) -> None:
    harness.answers("Six months [1].")

    turn = harness.service.ask("c1", "warranty", document_ids=["policy"])

    assert harness.answer_sources() == ["policy.pdf"]
    assert [c.document_id for c in turn.answer.citations] == ["policy"]


def test_failed_turn_is_not_added_to_history(harness: Harness) -> None:
    harness.answers(A1)
    harness.service.ask("c1", Q1)
    harness.rewrites(STANDALONE, STANDALONE)
    harness.answer_llm.error = RuntimeError("rate limited")

    with pytest.raises(LLMError):
        harness.service.ask("c1", FOLLOW_UP)

    harness.answer_llm.error = None
    harness.answers("Six months [1].")
    harness.service.ask("c1", FOLLOW_UP)
    assert harness.condense_history() == [Q1, A1]


def test_rewrite_failure_raises_llm_error(harness: Harness) -> None:
    harness.answers(A1)
    harness.service.ask("c1", Q1)
    harness.condense_llm.error = RuntimeError("timeout")

    with pytest.raises(LLMError, match="process the question"):
        harness.service.ask("c1", FOLLOW_UP)


def test_blank_rewrite_falls_back_to_the_original_question(harness: Harness) -> None:
    harness.answers(A1, "Six months [1].")
    harness.rewrites("   ")
    harness.service.ask("c1", Q1)

    turn = harness.service.ask("c1", "warranty refurbished devices")

    assert turn.standalone_question == "warranty refurbished devices"


@pytest.mark.parametrize("question", ["", "   "])
def test_blank_question_is_rejected_without_model_calls(
    harness: Harness, question: str
) -> None:
    with pytest.raises(ValueError):
        harness.service.ask("c1", question)

    assert harness.condense_llm.prompts == [] and harness.answer_llm.prompts == []


def test_reset_forgets_the_conversation(harness: Harness) -> None:
    harness.answers(A1, A1)
    harness.service.ask("c1", Q1)

    harness.service.reset("c1")
    harness.service.ask("c1", Q1)

    assert harness.condense_llm.prompts == []


def test_stored_state_round_trips_through_the_checkpoint_serializer(
    store: VectorStore,
) -> None:
    # The serializer only restores allow-listed types, so a missing entry
    # would come back as raw data instead of the application types.
    checkpointer = create_checkpointer()
    llm = FakeChatModel(responses=[grounded_answer(A1)])
    rag = RagService(store, llm, top_k=4, min_score=0.1)
    ConversationService(rag, llm, max_turns=5, checkpointer=checkpointer).ask("c1", Q1)

    saved = checkpointer.get_tuple({"configurable": {"thread_id": "c1"}})

    assert saved is not None
    values = saved.checkpoint["channel_values"]
    assert isinstance(values["answer"], RagAnswer)
    assert isinstance(values["answer"].citations[0], Citation)
    assert isinstance(values["chunks"][0], RetrievedChunk)
    assert isinstance(values["chunks"][0].chunk, DocumentChunk)
