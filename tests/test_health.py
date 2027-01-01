"""API tests for the health-check endpoint."""

from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import __version__
from app.core.config import Settings
from app.main import create_app


def test_health_returns_service_status(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app_name": "AI RAG Chatbot",
        "version": __version__,
        "environment": "test",
        "openai_configured": False,
    }


def test_health_reports_openai_configured_when_key_present(
    settings: Settings, tmp_path: Path
) -> None:
    configured = settings.model_copy(
        update={
            "openai_api_key": SecretStr("sk-test"),
            "chroma_persist_dir": str(tmp_path / "chroma"),
        }
    )
    app = create_app(configured)
    with TestClient(app) as client:
        body = client.get("/api/v1/health").json()
        services_built = app.state.services is not None

    assert body["openai_configured"] is True
    assert "sk-test" not in str(body)
    assert services_built


def test_health_is_mounted_under_configured_prefix(settings: Settings) -> None:
    custom = settings.model_copy(update={"api_prefix": "/api/v2"})
    with TestClient(create_app(custom)) as client:
        assert client.get("/api/v2/health").status_code == 200
        assert client.get("/api/v1/health").status_code == 404
