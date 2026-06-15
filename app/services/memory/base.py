from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.models import ConversationTurn


@runtime_checkable
class MemoryService(Protocol):
    """Persistent conversation memory.

    All methods are async; in-memory implementations should still be defined
    as `async def` to keep the call-sites uniform and to leave room for I/O
    backends (Postgres, Redis) without changing callers.
    """

    async def get_or_create_session_id(self, session_id: str | None) -> str: ...

    async def add_user_message(self, session_id: str, message: str) -> None: ...

    async def add_agent_message(self, session_id: str, message: str) -> None: ...

    async def get_history(self, session_id: str) -> list[ConversationTurn]: ...

    async def get_memory_size(self, session_id: str) -> int: ...
