"""API tests for the shared error response format."""

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import Services
from app.core.config import Settings
from app.main import create_app


def test_unknown_route_uses_error_format(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/missing")

    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "Not Found", "details": None}
    }


def test_wrong_method_uses_error_format_and_keeps_allow_header(api_client: TestClient) -> None:
    response = api_client.put("/api/v1/chat")

    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"
    assert "POST" in response.headers["allow"]


def test_unexpected_error_returns_generic_internal_error(
    settings: Settings, services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database password is hunter2")

    monkeypatch.setattr(services.conversations, "ask", explode)
    app = create_app(settings, services)

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/api/v1/chat", json={"question": "anything"})

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred.",
            "details": None,
        }
    }
