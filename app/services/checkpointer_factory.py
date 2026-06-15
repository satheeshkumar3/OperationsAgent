from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from app.config import Settings


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[object]:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg_pool import AsyncConnectionPool

    async with AsyncConnectionPool(
        conninfo=settings.database_url_sync,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    ) as pool:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        yield saver
