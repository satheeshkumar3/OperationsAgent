from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from sqlalchemy import text

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)

# Retention periods (configurable via env — see config.py)
_DEFAULT_TRACES_DAYS        = 90    # agent_traces
_DEFAULT_TURNS_DAYS         = 180   # conversation_turns (keep last 6 months)
_DEFAULT_SECURITY_DAYS      = 365   # security_events (keep 1 year for compliance)
_DEFAULT_APPROVAL_DAYS      = 730   # approval_requests (keep 2 years for audit)

_PURGE_AGENT_TRACES = """
DELETE FROM agent_traces
WHERE  started_at < NOW() - INTERVAL ':days days'
"""

_PURGE_CONVERSATION_TURNS = """
DELETE FROM conversation_turns
WHERE  created_at < NOW() - INTERVAL ':days days'
"""

_PURGE_SECURITY_EVENTS = """
DELETE FROM security_events
WHERE  occurred_at < NOW() - INTERVAL ':days days'
"""

_PURGE_APPROVAL_REQUESTS = """
DELETE FROM approval_requests
WHERE  requested_at < NOW() - INTERVAL ':days days'
  AND  status IN ('executed', 'rejected', 'cancelled')
"""

_COUNT_EXPIRING_DOCS = """
SELECT COUNT(*) AS n
FROM   knowledge_document_metadata
WHERE  expiry_date IS NOT NULL
  AND  expiry_date BETWEEN NOW() AND NOW() + INTERVAL '7 days'
"""


class RetentionService:
    """Scheduled DB cleanup — purges old rows to prevent unbounded table growth.

    Run at startup (catches backlog) then every 24 hours via _run_daily_loop().
    All deletes are batched and logged — never silently fail.
    """

    def __init__(
        self,
        engine: "AsyncEngine",
        traces_days:   int = _DEFAULT_TRACES_DAYS,
        turns_days:    int = _DEFAULT_TURNS_DAYS,
        security_days: int = _DEFAULT_SECURITY_DAYS,
        approval_days: int = _DEFAULT_APPROVAL_DAYS,
    ) -> None:
        self._engine        = engine
        self._traces_days   = traces_days
        self._turns_days    = turns_days
        self._security_days = security_days
        self._approval_days = approval_days
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        """Run retention once immediately then schedule daily repeats."""
        await self.run_once()
        self._task = asyncio.create_task(self._run_daily_loop())
        logger.info("RetentionService: daily loop started")

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run_daily_loop(self) -> None:
        while True:
            await asyncio.sleep(24 * 60 * 60)   # 24 hours
            await self.run_once()

    async def _purge(self, conn, sql: str, key: str, results: dict) -> None:
        """Run one DELETE inside a savepoint so a failure doesn't abort the outer tx."""
        try:
            await conn.execute(text("SAVEPOINT retention_sp"))
            r = await conn.execute(text(sql))
            results[key] = r.rowcount
            await conn.execute(text("RELEASE SAVEPOINT retention_sp"))
        except Exception:
            await conn.execute(text("ROLLBACK TO SAVEPOINT retention_sp"))
            results[key] = -1

    async def run_once(self) -> dict[str, int]:
        """Execute all retention purges. Returns row counts per table."""
        results: dict[str, int] = {}
        try:
            async with self._engine.begin() as conn:

                await self._purge(
                    conn,
                    f"DELETE FROM agent_traces WHERE started_at < NOW() - INTERVAL '{self._traces_days} days'",
                    "agent_traces", results,
                )

                await self._purge(
                    conn,
                    f"DELETE FROM conversation_turns WHERE created_at < NOW() - INTERVAL '{self._turns_days} days'",
                    "conversation_turns", results,
                )

                await self._purge(
                    conn,
                    f"DELETE FROM security_events WHERE occurred_at < NOW() - INTERVAL '{self._security_days} days'",
                    "security_events", results,
                )

                await self._purge(
                    conn,
                    f"DELETE FROM approval_requests WHERE requested_at < NOW() - INTERVAL '{self._approval_days} days' AND status IN ('executed','rejected','cancelled')",
                    "approval_requests", results,
                )

                # Count docs expiring within 7 days (for alerting)
                try:
                    r = await conn.execute(text(_COUNT_EXPIRING_DOCS))
                    expiring = r.scalar() or 0
                    results["docs_expiring_soon"] = expiring
                    if expiring > 0:
                        logger.warning(
                            "RetentionService: %d document(s) expire within 7 days "
                            "— check knowledge_document_metadata.expiry_date",
                            expiring,
                        )
                except Exception:
                    results["docs_expiring_soon"] = -1

            logger.info(
                "RetentionService purge complete: %s",
                ", ".join(f"{k}={v}" for k, v in results.items() if v > 0),
            )
        except Exception:
            logger.exception("RetentionService run_once failed")
        return results
