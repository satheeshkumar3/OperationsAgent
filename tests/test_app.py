"""End-to-end tests for the agent endpoint.

We use TestClient as a context manager so FastAPI's lifespan runs (without
this, the app's startup wiring — including the LangGraph checkpointer and
memory backend — never executes and `app.state.agent` is unset).
"""
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch
import pytest

from app.exceptions import BackendServiceError
from app.main import create_app


@pytest.fixture
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def test_workflow_blocks_unauthorized_restricted_request(client) -> None:
    response = client.post(
        "/api/v1/chat/agent",
        json={"message": "freeze account 12345", "session_id": "test-session"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["route"] == "blocked"
    assert payload["source"] == "guardrail"
    assert payload["guardrail"]["allowed"] is False


def test_retrieval_request_creates_trace_record(client) -> None:
    workflow_response = client.post(
        "/api/v1/chat/agent",
        json={"message": "what is the kyc policy", "session_id": "trace-session"},
    )

    assert workflow_response.status_code == 200
    trace_response = client.get("/api/v1/observability/traces")

    assert trace_response.status_code == 200
    traces = trace_response.json()
    assert len(traces) >= 1
    assert traces[0]["route"] in {"retrieval", "blocked", "tool", "basic"}


def test_agent_endpoint_works_without_llm_provider(client) -> None:
    response = client.post(
        "/api/v1/chat/agent",
        json={"message": "what is the kyc policy", "session_id": "agent-session"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["llm_enabled"] is False
    assert payload["route"] in {"retrieval", "basic", "tool", "blocked"}


def test_backend_error_is_translated_to_api_error(client) -> None:
    with patch(
        "app.services.backend_client.BackendClient.fetch_customers",
        new=AsyncMock(side_effect=BackendServiceError("backend unavailable")),
    ):
        response = client.post(
            "/api/v1/chat/agent",
            json={"message": "show me all customers"},
        )

    assert response.status_code == 502
