"""API tests for uploading and managing documents."""

import re
from collections.abc import Iterator
from datetime import datetime

import httpx2
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import Services
from app.core.config import Settings
from app.main import create_app
from tests.conftest import PdfFactory
from tests.fakes import KeywordEmbeddings

DOCUMENTS = "/api/v1/documents"
WARRANTY = "The warranty covers manufacturing defects for two years."
RETURNS = "Returns are accepted within thirty days with a receipt."


def upload(
    client: TestClient,
    data: bytes,
    filename: str = "manual.pdf",
    content_type: str = "application/pdf",
) -> httpx2.Response:
    return client.post(DOCUMENTS, files={"file": (filename, data, content_type)})


def assert_error(response: httpx2.Response, status_code: int, code: str) -> dict:
    assert response.status_code == status_code, response.text
    error = response.json()["error"]
    assert error["code"] == code
    assert error["message"]
    return error


@pytest.fixture
def small_limit_client(settings: Settings, services: Services) -> Iterator[TestClient]:
    limited = settings.model_copy(update={"max_upload_size_mb": 1})
    with TestClient(create_app(limited, services)) as client:
        yield client


def test_upload_indexes_pdf_and_reports_metadata(
    api_client: TestClient, make_pdf: PdfFactory
) -> None:
    response = upload(api_client, make_pdf([WARRANTY, "", RETURNS]))

    assert response.status_code == 201, response.text
    body = response.json()
    assert re.fullmatch(r"[0-9a-f]{16}", body["document_id"])
    assert body["filename"] == "manual.pdf"
    assert body["page_count"] == 3
    assert body["chunk_count"] == 2
    assert body["empty_pages"] == [2]
    assert datetime.fromisoformat(body["uploaded_at"]).tzinfo is not None


def test_uploaded_document_is_listed_and_retrievable(
    api_client: TestClient, make_pdf: PdfFactory
) -> None:
    first = upload(api_client, make_pdf([WARRANTY]), "warranty.pdf").json()
    second = upload(api_client, make_pdf([RETURNS]), "returns.pdf").json()

    listing = api_client.get(DOCUMENTS).json()
    detail = api_client.get(f"{DOCUMENTS}/{first['document_id']}")

    assert listing["total"] == 2
    assert {d["document_id"] for d in listing["documents"]} == {
        first["document_id"],
        second["document_id"],
    }
    assert detail.status_code == 200
    assert detail.json() == {k: v for k, v in first.items() if k != "empty_pages"}


def test_reuploading_the_same_file_replaces_it(
    api_client: TestClient, make_pdf: PdfFactory
) -> None:
    pdf = make_pdf([WARRANTY])
    upload(api_client, pdf, "manual.pdf")
    upload(api_client, pdf, "manual-copy.pdf")

    listing = api_client.get(DOCUMENTS).json()

    assert listing["total"] == 1
    assert listing["documents"][0]["filename"] == "manual-copy.pdf"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("../../etc/evil.pdf", "evil.pdf"),
        ("C:\\Users\\me\\report.pdf", "report.pdf"),
        ("..", "document.pdf"),
        ("x" * 300 + ".pdf", "x" * 255),
    ],
)
def test_upload_filename_is_sanitized(
    api_client: TestClient, make_pdf: PdfFactory, filename: str, expected: str
) -> None:
    response = upload(api_client, make_pdf([WARRANTY]), filename)

    assert response.status_code == 201, response.text
    assert response.json()["filename"] == expected


def test_non_pdf_upload_is_rejected_as_unsupported(api_client: TestClient) -> None:
    response = upload(api_client, b"plain text, not a PDF", "notes.pdf")

    assert_error(response, 415, "unsupported_file_type")
    assert api_client.get(DOCUMENTS).json()["total"] == 0


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b"", "invalid_document"),
        (b"%PDF-1.7\nthis is not really a pdf", "invalid_document"),
    ],
)
def test_unreadable_pdf_is_rejected(api_client: TestClient, data: bytes, code: str) -> None:
    assert_error(upload(api_client, data), 422, code)


def test_encrypted_pdf_is_rejected(api_client: TestClient, make_pdf: PdfFactory) -> None:
    pdf = make_pdf([WARRANTY], password="secret")

    assert_error(upload(api_client, pdf), 422, "invalid_document")


def test_scanned_pdf_without_text_is_rejected(
    api_client: TestClient, make_pdf: PdfFactory
) -> None:
    pdf = make_pdf([""], image_only_pages=(1,))

    assert_error(upload(api_client, pdf), 422, "no_extractable_text")


def test_upload_over_the_size_limit_is_rejected(small_limit_client: TestClient) -> None:
    data = b"%PDF-1.7\n" + b"0" * (1024 * 1024)

    error = assert_error(upload(small_limit_client, data), 413, "file_too_large")
    assert error["message"] == "'manual.pdf' exceeds the maximum upload size of 1 MB."


def test_oversized_request_is_rejected_before_parsing(small_limit_client: TestClient) -> None:
    data = b"%PDF-1.7\n" + b"0" * (2 * 1024 * 1024)

    error = assert_error(upload(small_limit_client, data), 413, "file_too_large")
    assert error["message"].startswith("The request exceeds")


def test_upload_without_file_is_a_validation_error(api_client: TestClient) -> None:
    response = api_client.post(DOCUMENTS, data={"other": "value"})

    error = assert_error(response, 422, "validation_error")
    assert error["details"][0]["loc"] == ["body", "file"]


def test_embedding_failure_returns_bad_gateway(
    api_client: TestClient,
    make_pdf: PdfFactory,
    keyword_embeddings: KeywordEmbeddings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("provider down")

    monkeypatch.setattr(keyword_embeddings, "embed_documents", fail)

    error = assert_error(upload(api_client, make_pdf([WARRANTY])), 502, "embedding_failed")
    assert "provider down" not in error["message"]


def test_delete_removes_document(api_client: TestClient, make_pdf: PdfFactory) -> None:
    document_id = upload(api_client, make_pdf([WARRANTY])).json()["document_id"]

    response = api_client.delete(f"{DOCUMENTS}/{document_id}")

    assert response.status_code == 204
    assert response.content == b""
    assert api_client.get(DOCUMENTS).json() == {"documents": [], "total": 0}
    assert_error(api_client.get(f"{DOCUMENTS}/{document_id}"), 404, "document_not_found")


@pytest.mark.parametrize("method", ["get", "delete"])
def test_unknown_document_returns_not_found(api_client: TestClient, method: str) -> None:
    response = api_client.request(method, f"{DOCUMENTS}/0123456789abcdef")

    error = assert_error(response, 404, "document_not_found")
    assert "0123456789abcdef" in error["message"]


def test_malformed_document_id_is_a_validation_error(api_client: TestClient) -> None:
    response = api_client.get(f"{DOCUMENTS}/not-an-id")

    assert_error(response, 422, "validation_error")


@pytest.mark.parametrize(
    ("method", "path"),
    [("get", DOCUMENTS), ("get", f"{DOCUMENTS}/0123456789abcdef")],
)
def test_document_endpoints_require_openai_configuration(
    client: TestClient, method: str, path: str
) -> None:
    response = client.request(method, path)

    error = assert_error(response, 503, "service_not_configured")
    assert "OPENAI_API_KEY" in error["message"]


def test_upload_requires_openai_configuration(client: TestClient, make_pdf: PdfFactory) -> None:
    assert_error(upload(client, make_pdf([WARRANTY])), 503, "service_not_configured")
