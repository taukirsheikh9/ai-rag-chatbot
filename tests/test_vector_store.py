"""Tests for ChromaDB storage and semantic retrieval."""

import uuid
from unittest.mock import MagicMock

import pytest
from chromadb.api import ClientAPI
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, EmbeddingError, VectorStoreError
from app.ingestion.chunker import DocumentChunk, make_chunk_id
from app.retrieval.vector_store import StoredDocument, VectorStore, create_vector_store
from tests.fakes import KeywordEmbeddings


def _chunk(
    text: str, *, document_id: str = "doc-a", page: int = 1, index: int = 0
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=make_chunk_id(document_id, page, index),
        document_id=document_id,
        filename=f"{document_id}.pdf",
        page_number=page,
        chunk_index=index,
        text=text,
    )


WARRANTY = _chunk("The warranty covers manufacturing defects for two years.", page=3, index=0)
RETURNS = _chunk("Returns are accepted within thirty days with a receipt.", page=5, index=1)
SHIPPING = _chunk("Shipping is free for orders above fifty dollars.", page=7, index=2)


class FailingEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("provider unavailable")

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("provider unavailable")


def test_search_ranks_relevant_chunk_first_with_source_metadata(
    vector_store: VectorStore,
) -> None:
    vector_store.add_chunks([WARRANTY, RETURNS, SHIPPING])

    results = vector_store.search("How long does the warranty last?", top_k=3)

    assert results[0].chunk == WARRANTY
    assert results[0].chunk.filename == "doc-a.pdf"
    assert results[0].chunk.page_number == 3
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_identical_text_scores_close_to_one(vector_store: VectorStore) -> None:
    vector_store.add_chunks([WARRANTY])

    [result] = vector_store.search(WARRANTY.text, top_k=1)

    assert result.score == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize(("top_k", "expected"), [(1, 1), (2, 2), (10, 3)])
def test_top_k_limits_number_of_results(
    vector_store: VectorStore, top_k: int, expected: int
) -> None:
    vector_store.add_chunks([WARRANTY, RETURNS, SHIPPING])

    assert len(vector_store.search("warranty returns shipping", top_k=top_k)) == expected


def test_document_filter_restricts_results_to_selected_documents(
    vector_store: VectorStore,
) -> None:
    other = _chunk("The warranty for doc B is five years.", document_id="doc-b")
    vector_store.add_chunks([WARRANTY])
    vector_store.add_chunks([other])

    results = vector_store.search("warranty years", top_k=5, document_ids=["doc-b"])

    assert [result.chunk for result in results] == [other]


def test_empty_document_filter_returns_nothing(vector_store: VectorStore) -> None:
    vector_store.add_chunks([WARRANTY])

    assert vector_store.search("warranty", top_k=5, document_ids=[]) == []


def test_min_score_drops_unrelated_chunks(vector_store: VectorStore) -> None:
    vector_store.add_chunks([WARRANTY, RETURNS, SHIPPING])

    assert vector_store.search("quantum chromodynamics lattice", top_k=3, min_score=0.2) == []
    relevant = vector_store.search("warranty defects", top_k=3, min_score=0.2)
    assert [result.chunk for result in relevant] == [WARRANTY]


def test_search_on_empty_store_returns_nothing_without_embedding(
    vector_store: VectorStore, keyword_embeddings: KeywordEmbeddings
) -> None:
    assert vector_store.search("anything", top_k=4) == []
    assert keyword_embeddings.query_calls == 0


@pytest.mark.parametrize(("query", "top_k"), [("   ", 4), ("warranty", 0)])
def test_invalid_search_arguments_are_rejected(
    vector_store: VectorStore, query: str, top_k: int
) -> None:
    with pytest.raises(ValueError):
        vector_store.search(query, top_k=top_k)


def test_reingesting_a_document_replaces_its_previous_chunks(
    vector_store: VectorStore,
) -> None:
    vector_store.add_chunks([WARRANTY, RETURNS, SHIPPING])
    rechunked = _chunk("Updated: the warranty now covers three years.", page=3, index=0)

    vector_store.add_chunks([rechunked])

    assert vector_store.count() == 1
    [result] = vector_store.search("warranty", top_k=5)
    assert result.chunk == rechunked


def test_large_inputs_are_written_in_batches(
    keyword_embeddings: KeywordEmbeddings, chroma_client: ClientAPI
) -> None:
    collection = chroma_client.create_collection(
        f"t-{uuid.uuid4().hex}", embedding_function=None
    )
    store = VectorStore(collection, keyword_embeddings, batch_size=2)
    chunks = [_chunk(f"Section {i} text.", page=i, index=i) for i in range(1, 6)]

    assert store.add_chunks(chunks) == 5
    assert store.count() == 5
    assert keyword_embeddings.document_calls == 1


def test_delete_document_removes_only_that_document(vector_store: VectorStore) -> None:
    other = _chunk("Other document content.", document_id="doc-b")
    vector_store.add_chunks([WARRANTY, RETURNS])
    vector_store.add_chunks([other])

    assert vector_store.delete_document("doc-a") == 2
    assert vector_store.count() == 1
    assert [r.chunk for r in vector_store.search("content", top_k=5)] == [other]


def test_delete_unknown_document_returns_zero(vector_store: VectorStore) -> None:
    vector_store.add_chunks([WARRANTY])

    assert vector_store.delete_document("missing") == 0
    assert vector_store.count() == 1


def test_list_documents_summarizes_each_document_newest_first(
    vector_store: VectorStore,
) -> None:
    vector_store.add_chunks(
        [WARRANTY, RETURNS],
        document_metadata={"page_count": 9, "uploaded_at": "2026-01-01T10:00:00+00:00"},
    )
    vector_store.add_chunks(
        [_chunk("Other document content.", document_id="doc-b")],
        document_metadata={"page_count": 1, "uploaded_at": "2026-01-02T10:00:00+00:00"},
    )

    documents = vector_store.list_documents()

    assert documents == [
        StoredDocument("doc-b", "doc-b.pdf", 1, 1, "2026-01-02T10:00:00+00:00"),
        StoredDocument("doc-a", "doc-a.pdf", 9, 2, "2026-01-01T10:00:00+00:00"),
    ]


def test_document_metadata_does_not_override_chunk_metadata(
    vector_store: VectorStore,
) -> None:
    vector_store.add_chunks([WARRANTY], document_metadata={"filename": "spoofed.pdf"})

    [result] = vector_store.search("warranty", top_k=1)

    assert result.chunk == WARRANTY


def test_get_document_returns_summary_or_none(vector_store: VectorStore) -> None:
    vector_store.add_chunks(
        [WARRANTY, RETURNS, SHIPPING],
        document_metadata={"page_count": 7, "uploaded_at": "2026-01-01T10:00:00+00:00"},
    )

    assert vector_store.get_document("doc-a") == StoredDocument(
        "doc-a", "doc-a.pdf", 7, 3, "2026-01-01T10:00:00+00:00"
    )
    assert vector_store.get_document("missing") is None


def test_list_documents_on_empty_store_returns_nothing(vector_store: VectorStore) -> None:
    assert vector_store.list_documents() == []


def test_embedding_failure_raises_and_leaves_store_unchanged(
    settings: Settings, chroma_client: ClientAPI
) -> None:
    isolated = settings.model_copy(
        update={"chroma_collection_name": f"t-{uuid.uuid4().hex}"}
    )
    healthy = create_vector_store(isolated, KeywordEmbeddings(), chroma_client)
    healthy.add_chunks([WARRANTY])
    failing = create_vector_store(isolated, FailingEmbeddings(), chroma_client)

    with pytest.raises(EmbeddingError):
        failing.add_chunks([RETURNS, WARRANTY])
    with pytest.raises(EmbeddingError):
        failing.search("warranty", top_k=2)
    assert healthy.count() == 1


def test_database_failure_raises_vector_store_error(
    keyword_embeddings: KeywordEmbeddings,
) -> None:
    collection = MagicMock()
    collection.count.return_value = 3
    collection.query.side_effect = RuntimeError("database is locked")
    store = VectorStore(collection, keyword_embeddings)

    with pytest.raises(VectorStoreError, match="search"):
        store.search("warranty", top_k=2)


def test_collection_built_with_another_embedding_model_is_rejected(
    settings: Settings, keyword_embeddings: KeywordEmbeddings, chroma_client: ClientAPI
) -> None:
    name = f"t-{uuid.uuid4().hex}"
    original = settings.model_copy(
        update={"chroma_collection_name": name, "openai_embedding_model": "model-a"}
    )
    changed = original.model_copy(update={"openai_embedding_model": "model-b"})
    create_vector_store(original, keyword_embeddings, chroma_client)

    with pytest.raises(ConfigurationError, match="model-a"):
        create_vector_store(changed, keyword_embeddings, chroma_client)
