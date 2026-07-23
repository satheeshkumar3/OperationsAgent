from __future__ import annotations

import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import ConversationTurn


class PostgresMemoryService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get_or_create_session_id(self, session_id: str | None) -> str:
        # We don't pre-insert anything for empty sessions; rows are created
        # lazily when add_user_message / add_agent_message is called. The
        # contract is just "return a stable id".
        if session_id and session_id.strip():
            return session_id.strip()
        return str(uuid.uuid4())

    _username: str = "anonymous"

    def with_username(self, username: str) -> "PostgresMemoryService":
        """Return a copy bound to the given username for session tracking."""
        svc = PostgresMemoryService(self._session_factory)
        svc._username = username
        return svc

    async def add_user_message(self, session_id: str, message: str) -> None:
        await self._insert_turn(session_id, role="user", message=message)

    async def add_agent_message(self, session_id: str, message: str) -> None:
        await self._insert_turn(session_id, role="agent", message=message)

    async def _insert_turn(self, session_id: str, role: str, message: str) -> None:
        async with self._session_factory() as session:
            await session.execute(
                text(
                    "INSERT INTO conversation_turns (session_id, role, message, username) "
                    "VALUES (:session_id, :role, :message, :username)"
                ),
                {"session_id": session_id, "role": role, "message": message, "username": self._username},
            )
            await session.commit()

    # Maximum turns fetched per session. The agent slices to [-4:] / [-6:]
    # anyway, so fetching more than this is pure waste.
    _HISTORY_LIMIT = 50

    async def get_history(self, session_id: str) -> list[ConversationTurn]:
        async with self._session_factory() as session:
            result = await session.execute(
                text(
                    "SELECT role, message FROM ("
                    "  SELECT id, role, message FROM conversation_turns "
                    "  WHERE session_id = :session_id "
                    "  ORDER BY id DESC "
                    "  LIMIT :limit"
                    ") sub ORDER BY id ASC"
                ),
                {"session_id": session_id, "limit": self._HISTORY_LIMIT},
            )
            rows = result.all()
        return [ConversationTurn(role=row.role, message=row.message) for row in rows]

    async def get_memory_size(self, session_id: str) -> int:
        async with self._session_factory() as session:
            result = await session.execute(
                text(
                    "SELECT COUNT(*) AS n FROM conversation_turns "
                    "WHERE session_id = :session_id"
                ),
                {"session_id": session_id},
            )
            row = result.one()
        return int(row.n)
