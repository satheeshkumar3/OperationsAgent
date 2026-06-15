"""Phase 1 acceptance test.

Two calls in the same session_id must accumulate memory_size, proving the
memory backend is actually persisting across requests (not silently
re-initialising). Doesn't require Postgres — the in-memory backend is
exercised here, since DATABASE_URL is unset under the test environment.
A live-Postgres equivalent is in test_memory_service.py.
"""
from fastapi.testclient import TestClient
import pytest

from app.main import create_app


@pytest.fixture
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def test_memory_accumulates_across_calls_in_same_session(client) -> None:
    session_id = "phase1-acceptance-session"

    first = client.post(
        "/api/v1/chat/agent",
        json={"message": "what is the kyc policy", "session_id": session_id},
    )
    second = client.post(
        "/api/v1/chat/agent",
        json={"message": "what is the card dispute policy", "session_id": session_id},
    )

    assert first.status_code == 200 and second.status_code == 200
    # First call persists 1 user + 1 agent turn = 2.
    # Second call sees those 2 then adds another user + agent = 4.
    assert first.json()["memory_size"] == 2
    assert second.json()["memory_size"] == 4
    # Same session id echoed back both times.
    assert first.json()["session_id"] == session_id
    assert second.json()["session_id"] == session_id
