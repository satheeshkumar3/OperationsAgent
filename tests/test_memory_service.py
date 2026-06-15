"""Memory backend tests.

In-memory tests run unconditionally. Postgres tests skip when DATABASE_URL
isn't set, so this file is safe to run in CI without a live database.
"""
from __future__ import annotations

import os
import uuid

import pytest

from app.config import load_settings
from app.services.memory.factory import build_memory_service
from app.services.memory.in_memory import InMemoryMemoryService


@pytest.mark.asyncio
async def test_in_memory_session_lifecycle_round_trips_history() -> None:
    service = InMemoryMemoryService()

    session_id = await service.get_or_create_session_id(None)
    assert session_id  # uuid generated

    await service.add_user_message(session_id, "hello")
    await service.add_agent_message(session_id, "hi there")

    history = await service.get_history(session_id)
    assert [(turn.role, turn.message) for turn in history] == [
        ("user", "hello"),
        ("agent", "hi there"),
    ]
    assert await service.get_memory_size(session_id) == 2


@pytest.mark.asyncio
async def test_in_memory_reuses_supplied_session_id_and_strips_whitespace() -> None:
    service = InMemoryMemoryService()

    resolved = await service.get_or_create_session_id("  abc-123  ")

    assert resolved == "abc-123"
    # Session must exist as an empty bucket so size queries don't blow up.
    assert await service.get_memory_size(resolved) == 0


@pytest.mark.asyncio
async def test_in_memory_unknown_session_returns_empty_history() -> None:
    service = InMemoryMemoryService()
    assert await service.get_history("never-seen") == []
    assert await service.get_memory_size("never-seen") == 0


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL not set; skipping Postgres integration test",
)
async def test_postgres_memory_persists_and_isolates_sessions() -> None:
    """End-to-end check that PostgresMemoryService persists turns and scopes
    them to the correct session_id. Uses a unique session id per run so
    repeated runs don't collide in a shared database.
    """
    settings = load_settings()
    bundle = await build_memory_service(settings)
    try:
        session_a = f"test-session-a-{uuid.uuid4()}"
        session_b = f"test-session-b-{uuid.uuid4()}"

        await bundle.service.add_user_message(session_a, "ping")
        await bundle.service.add_agent_message(session_a, "pong")
        await bundle.service.add_user_message(session_b, "other session")

        history_a = await bundle.service.get_history(session_a)
        history_b = await bundle.service.get_history(session_b)

        assert [t.message for t in history_a] == ["ping", "pong"]
        assert [t.message for t in history_b] == ["other session"]
        assert await bundle.service.get_memory_size(session_a) == 2
        assert await bundle.service.get_memory_size(session_b) == 1
    finally:
        await bundle.aclose()
