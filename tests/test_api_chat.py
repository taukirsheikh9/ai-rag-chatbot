"""API tests for chatting with uploaded documents."""

import re

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.rag.service import NOT_FOUND_ANSWER
from tests.conftest import PdfFactory
from tests.fakes import FakeChatModel, grounded_answer

CHAT = "/api/v1/chat"
WARRANTY = "The warranty covers manufacturing defects for two years."
REFURBISHED = "The warranty for refurbished devices lasts six months."
QUESTION = "How long is the warranty for manufacturing defects?"
ANSWER = "Manufacturing defects are covered for two years [1]."


def upload(client: TestClient, pdf: bytes, filename: str) -> str:
    response = client.post("/api/v1/documents", files={"file": (filename, pdf, "application/pdf")})
    assert response.status_code == 201, response.text
    return response.json()["document_id"]


@pytest.fixture
def manual_id(api_client: TestClient, make_pdf: PdfFactory) -> str:
    return upload(api_client, make_pdf([WARRANTY]), "manual.pdf")


@pytest.fixture
def policy_id(api_client: TestClient, make_pdf: PdfFactory) -> str:
    return upload(api_client, make_pdf(["Intro page.", REFURBISHED]), "policy.pdf")


def test_chat_returns_grounded_answer_with_citations(
    api_client: TestClient, fake_llm: FakeChatModel, manual_id: str
) -> None:
    fake_llm.responses.append(grounded_answer(ANSWER))

    response = api_client.post(CHAT, json={"question": f"  {QUESTION}  "})

    assert response.status_code == 200, response.text
    body = response.json()
    assert re.fullmatch(r"[0-9a-f]{32}", body["conversation_id"])
    assert body["answer"] == ANSWER
    assert body["answer_found"] is True
    assert body["standalone_question"] == QUESTION
    [citation] = body["citations"]
    assert citation["source_number"] == 1
    assert citation["document_id"] == manual_id
    assert citation["filename"] == "manual.pdf"
    assert citation["page_number"] == 1
    assert citation["chunk_id"]
    assert citation["excerpt"] == WARRANTY
    assert 0 < citation["score"] <= 1


def test_follow_up_question_uses_conversation_history(
    api_client: TestClient, fake_llm: FakeChatModel, manual_id: str, policy_id: str
) -> None:
    standalone = "How long is the warranty for refurbished devices?"
    fake_llm.responses.extend(
        [
            grounded_answer(ANSWER),
            AIMessage(content=standalone),  # question rewrite
            grounded_answer("Six months [1]."),
        ]
    )
    first = api_client.post(CHAT, json={"question": QUESTION}).json()

    response = api_client.post(
        CHAT,
        json={"question": "And for refurbished ones?", "conversation_id": first["conversation_id"]},
    )

    body = response.json()
    assert response.status_code == 200, response.text
    assert body["conversation_id"] == first["conversation_id"]
    assert body["standalone_question"] == standalone
    assert body["answer"] == "Six months [1]."
    assert body["citations"][0]["document_id"] == policy_id
    assert body["citations"][0]["page_number"] == 2
    rewrite_prompt = [message.text for message in fake_llm.prompts[1]]
    assert QUESTION in rewrite_prompt and ANSWER in rewrite_prompt


def test_question_not_covered_by_documents_is_reported_as_not_found(
    api_client: TestClient, fake_llm: FakeChatModel, manual_id: str
) -> None:
    response = api_client.post(CHAT, json={"question": "What is the capital of France?"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == NOT_FOUND_ANSWER
    assert body["answer_found"] is False
    assert body["citations"] == []
    assert fake_llm.prompts == []  # no model call without relevant sources


def test_model_can_report_answer_not_found(
    api_client: TestClient, fake_llm: FakeChatModel, manual_id: str
) -> None:
    fake_llm.responses.append(grounded_answer("Not stated.", answer_found=False))

    body = api_client.post(
        CHAT, json={"question": "Does the warranty cover manufacturing defects abroad?"}
    ).json()

    assert len(fake_llm.prompts) == 1  # sources were found and sent to the model
    assert body["answer"] == NOT_FOUND_ANSWER
    assert body["answer_found"] is False
    assert body["citations"] == []


def test_chat_can_be_limited_to_selected_documents(
    api_client: TestClient, fake_llm: FakeChatModel, manual_id: str, policy_id: str
) -> None:
    # The answer is in the manual, but only the policy may be searched.
    response = api_client.post(CHAT, json={"question": QUESTION, "document_ids": [policy_id]})

    body = response.json()
    assert response.status_code == 200, response.text
    assert body["answer_found"] is False
    assert body["citations"] == []
    assert fake_llm.prompts == []


def test_reset_conversation_forgets_history(
    api_client: TestClient, fake_llm: FakeChatModel, manual_id: str
) -> None:
    fake_llm.responses.extend([grounded_answer(ANSWER), grounded_answer(ANSWER)])
    api_client.post(CHAT, json={"question": QUESTION, "conversation_id": "conv-1"})

    reset = api_client.delete("/api/v1/conversations/conv-1")
    body = api_client.post(
        CHAT, json={"question": "Which defects does the warranty cover?", "conversation_id": "conv-1"}
    ).json()

    assert reset.status_code == 204
    assert body["standalone_question"] == "Which defects does the warranty cover?"
    assert len(fake_llm.prompts) == 2  # two answers, no question rewrite


def test_reset_unknown_conversation_succeeds(api_client: TestClient) -> None:
    assert api_client.delete("/api/v1/conversations/never-used").status_code == 204


def test_reset_rejects_malformed_conversation_id(api_client: TestClient) -> None:
    response = api_client.delete("/api/v1/conversations/bad%20id")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "ok", "conversation_id": "not valid!"},
        {"question": "ok", "conversation_id": "x" * 65},
        {"question": "ok", "document_ids": []},
        {"question": "ok", "document_ids": ["not-a-document-id"]},
        {"question": "ok", "unexpected": True},
    ],
)
def test_invalid_chat_request_is_rejected(
    api_client: TestClient, fake_llm: FakeChatModel, payload: dict
) -> None:
    response = api_client.post(CHAT, json=payload)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"]
    assert all(set(detail) == {"loc", "msg", "type"} for detail in error["details"])
    assert fake_llm.prompts == []


def test_language_model_failure_returns_bad_gateway(
    api_client: TestClient, fake_llm: FakeChatModel, manual_id: str
) -> None:
    fake_llm.error = RuntimeError("upstream secret detail")

    response = api_client.post(CHAT, json={"question": QUESTION})

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "llm_failed"
    assert "secret" not in error["message"]


@pytest.mark.parametrize(
    ("method", "path"),
    [("post", CHAT), ("delete", "/api/v1/conversations/conv-1")],
)
def test_chat_requires_openai_configuration(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path, json={"question": QUESTION})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_not_configured"
