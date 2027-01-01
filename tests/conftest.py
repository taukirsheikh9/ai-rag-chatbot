"""Shared pytest fixtures."""

import uuid
from collections.abc import Callable, Iterator

import chromadb
import pymupdf
import pytest
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from fastapi.testclient import TestClient

from app.api.dependencies import Services
from app.core.config import Settings
from app.main import create_app
from app.rag.conversation import ConversationService
from app.rag.service import RagService
from app.retrieval.vector_store import VectorStore, create_vector_store
from tests.fakes import FakeChatModel, KeywordEmbeddings

PdfFactory = Callable[..., bytes]

_TEXT_AREA = pymupdf.Rect(72, 72, 540, 770)


@pytest.fixture
def keyword_embeddings() -> KeywordEmbeddings:
    return KeywordEmbeddings()


@pytest.fixture
def chroma_client() -> ClientAPI:
    """In-memory ChromaDB client (nothing is written to disk)."""
    return chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))


@pytest.fixture
def vector_store(
    settings: Settings, keyword_embeddings: KeywordEmbeddings, chroma_client: ClientAPI
) -> VectorStore:
    """Vector store backed by a uniquely named in-memory collection."""
    isolated = settings.model_copy(
        update={"chroma_collection_name": f"test-{uuid.uuid4().hex}"}
    )
    return create_vector_store(isolated, keyword_embeddings, chroma_client)


@pytest.fixture
def make_pdf() -> PdfFactory:
    """Return a factory that builds real PDF bytes in memory.

    Each entry in ``pages`` becomes one page; an empty string yields a blank
    page. ``image_only_pages`` (1-based) get an embedded image and no text,
    simulating scanned pages. ``password`` produces an encrypted PDF.
    """

    def _make(
        pages: list[str],
        *,
        image_only_pages: tuple[int, ...] = (),
        password: str | None = None,
    ) -> bytes:
        doc = pymupdf.open()
        for page_number, text in enumerate(pages, start=1):
            page = doc.new_page()
            if text:
                page.insert_textbox(_TEXT_AREA, text, fontsize=11)
            if page_number in image_only_pages:
                pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), 0)
                pixmap.clear_with(180)
                page.insert_image(_TEXT_AREA, pixmap=pixmap)
        if password:
            data = doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=password,
            )
        else:
            data = doc.tobytes()
        doc.close()
        return data

    return _make


@pytest.fixture
def settings() -> Settings:
    """Deterministic settings that ignore any developer ``.env`` file."""
    return Settings(
        _env_file=None,
        environment="test",
        log_format="text",
        openai_api_key=None,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    """Test client bound to an app built from the test settings."""
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def fake_llm() -> FakeChatModel:
    return FakeChatModel()


@pytest.fixture
def services(
    settings: Settings, vector_store: VectorStore, fake_llm: FakeChatModel
) -> Services:
    """Application services wired to offline fakes and an in-memory store."""
    rag = RagService(
        vector_store,
        fake_llm,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )
    conversations = ConversationService(
        rag, fake_llm, max_turns=settings.conversation_max_turns
    )
    return Services(vector_store=vector_store, conversations=conversations)


@pytest.fixture
def api_client(settings: Settings, services: Services) -> Iterator[TestClient]:
    """Test client for an app with working (offline) services."""
    with TestClient(create_app(settings, services)) as test_client:
        yield test_client
