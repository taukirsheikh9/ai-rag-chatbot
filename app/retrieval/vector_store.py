"""ChromaDB-backed storage and semantic search for document chunks."""

import logging
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    ConfigurationError,
    EmbeddingError,
    VectorStoreError,
)
from app.ingestion.chunker import DocumentChunk

logger = logging.getLogger(__name__)

# Stored on the collection so vectors from different models are never mixed.
_EMBEDDING_MODEL_KEY = "embedding_model"


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A stored chunk returned by a similarity search."""

    chunk: DocumentChunk
    score: float  # cosine similarity; higher means more relevant


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """Summary of a document held in the vector store."""

    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    uploaded_at: str  # ISO 8601, UTC


MetadataValue = str | int | float | bool


@contextmanager
def _vector_store_errors(operation: str) -> Iterator[None]:
    """Translate unexpected ChromaDB failures into ``VectorStoreError``."""
    try:
        yield
    except AppError:
        raise
    except Exception as exc:  # ChromaDB raises a variety of exception types
        logger.exception("Vector store operation failed", extra={"operation": operation})
        raise VectorStoreError(f"Vector store failed to {operation}.") from exc


class VectorStore:
    """Stores document chunks with their embeddings and retrieves them by meaning.

    Embeddings are computed by the injected LangChain ``Embeddings`` instance and
    passed to ChromaDB explicitly, so the collection never falls back to
    ChromaDB's built-in embedding model.
    """

    def __init__(
        self, collection: Collection, embeddings: Embeddings, batch_size: int = 256
    ) -> None:
        self._collection = collection
        self._embeddings = embeddings
        self._batch_size = batch_size

    def add_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        document_metadata: Mapping[str, MetadataValue] | None = None,
    ) -> int:
        """Embed and store chunks, replacing any existing chunks of the same documents.

        Embeddings are generated before anything is written, so an embedding
        failure leaves the store unchanged.

        Args:
            chunks: Chunks to store.
            document_metadata: Extra document-level fields (for example
                ``page_count``) stored with every chunk.

        Returns:
            The number of chunks stored.

        Raises:
            EmbeddingError: The embedding provider failed.
            VectorStoreError: ChromaDB failed to write.
        """
        if not chunks:
            return 0

        vectors = self._embed_documents([chunk.text for chunk in chunks])
        document_ids = sorted({chunk.document_id for chunk in chunks})
        extra = dict(document_metadata or {})

        with _vector_store_errors("store chunks"):
            # Remove stale chunks (e.g. from a previous run with other chunk settings).
            self._collection.delete(where={"document_id": {"$in": document_ids}})
            for start in range(0, len(chunks), self._batch_size):
                batch = chunks[start : start + self._batch_size]
                self._collection.upsert(
                    ids=[chunk.chunk_id for chunk in batch],
                    embeddings=vectors[start : start + self._batch_size],
                    documents=[chunk.text for chunk in batch],
                    metadatas=[{**extra, **chunk.metadata} for chunk in batch],
                )

        logger.info(
            "Stored chunks in vector store",
            extra={"document_ids": document_ids, "chunk_count": len(chunks)},
        )
        return len(chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Sequence[str] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Return the chunks most semantically similar to ``query``.

        Args:
            query: Natural-language search text.
            top_k: Maximum number of chunks to return.
            document_ids: If given, only search within these documents.
            min_score: If given, drop results with a lower cosine similarity.

        Returns:
            Chunks ordered from most to least similar. Empty if nothing matches.

        Raises:
            ValueError: ``query`` is blank or ``top_k`` is less than 1.
            EmbeddingError: The embedding provider failed.
            VectorStoreError: ChromaDB failed to read.
        """
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if document_ids is not None and not document_ids:
            return []

        with _vector_store_errors("count chunks"):
            available = self._collection.count()
        if available == 0:
            return []

        query_vector = self._embed_query(query)
        where: dict[str, Any] | None = (
            {"document_id": {"$in": list(document_ids)}} if document_ids else None
        )

        with _vector_store_errors("search"):
            result = self._collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k, available),
                where=where,
                include=["documents", "metadatas", "distances"],
            )

        retrieved = [
            RetrievedChunk(chunk=_chunk_from_record(text, metadata), score=1.0 - distance)
            for text, metadata, distance in zip(
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]
        if min_score is not None:
            retrieved = [item for item in retrieved if item.score >= min_score]

        logger.info(
            "Vector search completed",
            extra={
                "top_k": top_k,
                "result_count": len(retrieved),
                "filtered_documents": len(document_ids) if document_ids else 0,
            },
        )
        return retrieved

    def delete_document(self, document_id: str) -> int:
        """Delete every chunk of a document.

        Returns:
            The number of chunks deleted (0 if the document was not stored).
        """
        with _vector_store_errors("delete document"):
            ids = self._collection.get(where={"document_id": document_id}, include=[])[
                "ids"
            ]
            if ids:
                self._collection.delete(ids=ids)
        logger.info(
            "Deleted document from vector store",
            extra={"document_id": document_id, "chunk_count": len(ids)},
        )
        return len(ids)

    def count(self) -> int:
        """Return the total number of stored chunks."""
        with _vector_store_errors("count chunks"):
            return self._collection.count()

    def list_documents(self) -> list[StoredDocument]:
        """Summarize every stored document, most recently uploaded first."""
        with _vector_store_errors("list documents"):
            metadatas = self._collection.get(include=["metadatas"])["metadatas"] or []
        documents = _summarize(metadatas)
        return sorted(documents, key=lambda d: d.uploaded_at, reverse=True)

    def get_document(self, document_id: str) -> StoredDocument | None:
        """Summarize one stored document, or return ``None`` if it is not stored."""
        with _vector_store_errors("read document"):
            metadatas = self._collection.get(
                where={"document_id": document_id}, include=["metadatas"]
            )["metadatas"] or []
        documents = _summarize(metadatas)
        return documents[0] if documents else None

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._embeddings.embed_documents(texts)
        except Exception as exc:  # provider SDKs raise many exception types
            logger.exception("Embedding documents failed", extra={"count": len(texts)})
            raise EmbeddingError("Failed to generate document embeddings.") from exc

    def _embed_query(self, query: str) -> list[float]:
        try:
            return self._embeddings.embed_query(query)
        except Exception as exc:  # provider SDKs raise many exception types
            logger.exception("Embedding query failed")
            raise EmbeddingError("Failed to generate the query embedding.") from exc


def _chunk_from_record(text: str, metadata: Any) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=str(metadata["chunk_id"]),
        document_id=str(metadata["document_id"]),
        filename=str(metadata["filename"]),
        page_number=int(metadata["page_number"]),
        chunk_index=int(metadata["chunk_index"]),
        text=text,
    )


def _summarize(metadatas: Sequence[Mapping[str, Any]]) -> list[StoredDocument]:
    """Group chunk metadata into one summary per document."""
    chunk_counts: Counter[str] = Counter()
    first: dict[str, Mapping[str, Any]] = {}
    for metadata in metadatas:
        document_id = str(metadata["document_id"])
        chunk_counts[document_id] += 1
        first.setdefault(document_id, metadata)
    return [
        StoredDocument(
            document_id=document_id,
            filename=str(metadata["filename"]),
            page_count=int(metadata.get("page_count", 0)),
            chunk_count=chunk_counts[document_id],
            uploaded_at=str(metadata.get("uploaded_at", "")),
        )
        for document_id, metadata in first.items()
    ]


def create_chroma_client(settings: Settings) -> ClientAPI:
    """Create a persistent, local ChromaDB client with telemetry disabled."""
    with _vector_store_errors("open the database"):
        return chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )


def create_vector_store(
    settings: Settings, embeddings: Embeddings, client: ClientAPI
) -> VectorStore:
    """Open (or create) the configured collection and wrap it in a ``VectorStore``.

    Raises:
        ConfigurationError: The collection was built with a different
            embedding model than the one currently configured.
        VectorStoreError: ChromaDB could not open the collection.
    """
    model = settings.openai_embedding_model
    with _vector_store_errors("open the collection"):
        collection = client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={_EMBEDDING_MODEL_KEY: model},
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

    stored_model = (collection.metadata or {}).get(_EMBEDDING_MODEL_KEY)
    if stored_model != model:
        raise ConfigurationError(
            f"Collection '{collection.name}' was built with embedding model "
            f"'{stored_model}', but OPENAI_EMBEDDING_MODEL is '{model}'. Use a new "
            "CHROMA_COLLECTION_NAME or re-ingest the documents."
        )
    return VectorStore(collection, embeddings)
