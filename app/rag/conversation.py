"""Multi-turn conversations orchestrated with LangGraph.

Each user turn runs this graph::

    START -> condense_question -> retrieve --(chunks found)--> generate --> END
                                           \\--(no chunks)----> not_found -> END

``condense_question`` rewrites follow-ups ("and for refurbished ones?") into
standalone questions using the conversation history, so retrieval works on
the full meaning of the question. History is stored per conversation id by a
LangGraph checkpointer and trimmed to the most recent turns.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.core.exceptions import LLMError
from app.rag.prompts import CONDENSE_PROMPT
from app.rag.service import NOT_FOUND, RagAnswer, RagService
from app.retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

# Application types stored in graph state; the checkpoint serializer only
# restores types that are explicitly allowed.
_CHECKPOINT_TYPES = [
    ("app.ingestion.chunker", "DocumentChunk"),
    ("app.retrieval.vector_store", "RetrievedChunk"),
    ("app.rag.service", "Citation"),
    ("app.rag.service", "RagAnswer"),
]


class ConversationState(TypedDict, total=False):
    """LangGraph state for one conversation."""

    messages: Annotated[list[AnyMessage], add_messages]  # persisted history
    question: str  # the user's question for the current turn
    document_ids: list[str] | None
    search_query: str  # standalone version of ``question``
    chunks: list[RetrievedChunk]
    answer: RagAnswer


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """Result of one question in a conversation."""

    answer: RagAnswer
    standalone_question: str


def create_checkpointer() -> InMemorySaver:
    """In-process conversation memory (lost on restart, not shared between workers)."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES)
    return InMemorySaver(serde=serde)


class ConversationService:
    """Answers questions within a conversation, remembering previous turns."""

    def __init__(
        self,
        rag: RagService,
        llm: BaseChatModel,
        *,
        max_turns: int,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        self._rag = rag
        self._condense_chain = CONDENSE_PROMPT | llm | StrOutputParser()
        self._max_messages = max_turns * 2
        self._checkpointer = checkpointer or create_checkpointer()
        self._graph = self._build_graph().compile(checkpointer=self._checkpointer)

    def ask(
        self,
        conversation_id: str,
        question: str,
        *,
        document_ids: Sequence[str] | None = None,
    ) -> ConversationTurn:
        """Answer ``question`` in the context of the conversation's history.

        The turn is added to the history only if it completes successfully.

        Raises:
            ValueError: ``question`` is blank.
            EmbeddingError, VectorStoreError, LLMError: A dependency failed.
        """
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        config: RunnableConfig = {"configurable": {"thread_id": conversation_id}}
        state = self._graph.invoke(
            {
                "question": question,
                "document_ids": list(document_ids) if document_ids is not None else None,
            },
            config,
            durability="exit",  # store one checkpoint per turn, not per step
        )
        return ConversationTurn(
            answer=state["answer"], standalone_question=state["search_query"]
        )

    def reset(self, conversation_id: str) -> None:
        """Forget a conversation's history."""
        self._checkpointer.delete_thread(conversation_id)

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(ConversationState)
        graph.add_node("condense_question", self._condense_question)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_node("not_found", self._not_found)
        graph.add_edge(START, "condense_question")
        graph.add_edge("condense_question", "retrieve")
        graph.add_conditional_edges("retrieve", _route_after_retrieval)
        graph.add_edge("generate", END)
        graph.add_edge("not_found", END)
        return graph

    def _condense_question(self, state: ConversationState) -> ConversationState:
        question = state["question"]
        history = state.get("messages", [])
        if not history:
            return {"search_query": question}
        try:
            rewritten = self._condense_chain.invoke(
                {"history": history, "question": question}
            ).strip()
        except Exception as exc:  # provider SDKs raise many exception types
            logger.exception("Rewriting the follow-up question failed")
            raise LLMError("The language model failed to process the question.") from exc
        logger.info("Follow-up question rewritten", extra={"history_messages": len(history)})
        return {"search_query": rewritten or question}

    def _retrieve(self, state: ConversationState) -> ConversationState:
        chunks = self._rag.retrieve(
            state["search_query"], document_ids=state.get("document_ids")
        )
        return {"chunks": chunks}

    def _generate(self, state: ConversationState) -> ConversationState:
        answer = self._rag.generate(state["search_query"], state["chunks"])
        return self._record_turn(state, answer)

    def _not_found(self, state: ConversationState) -> ConversationState:
        logger.info("No relevant chunks found; answering not found")
        return self._record_turn(state, NOT_FOUND)

    def _record_turn(self, state: ConversationState, answer: RagAnswer) -> ConversationState:
        """Append the turn to the history, dropping turns beyond the limit."""
        history = state.get("messages", [])
        overflow = len(history) + 2 - self._max_messages
        removals = [RemoveMessage(id=m.id) for m in history[: max(overflow, 0)] if m.id]
        turn = [HumanMessage(state["question"]), AIMessage(answer.answer)]
        return {"answer": answer, "messages": [*removals, *turn]}


def _route_after_retrieval(state: ConversationState) -> Literal["generate", "not_found"]:
    return "generate" if state["chunks"] else "not_found"
