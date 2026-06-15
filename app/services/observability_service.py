from __future__ import annotations

import logging
import time
import uuid

from app.models import TraceRecord
from app.observability.trace_store import PostgresTraceStore

logger = logging.getLogger(__name__)


class ObservabilityService:
    def __init__(self, trace_store: PostgresTraceStore, trace_limit: int = 100) -> None:
        self._store       = trace_store
        self._trace_limit = trace_limit

    def start_trace(self) -> tuple[str, float]:
        """Return (trace_id, wall-clock start time)."""
        return str(uuid.uuid4()), time.perf_counter()

    def node_timer(self) -> float:
        """Return a per-node start timestamp."""
        return time.perf_counter()

    def elapsed_ms(self, start: float) -> int:
        return int((time.perf_counter() - start) * 1000)

    async def record_trace(
        self,
        trace_id: str,
        session_id: str,
        username: str,
        message: str,
        route: str,
        source: str,
        guardrail_category: str,
        guardrail_allowed: bool,
        started_at: float,
        llm_tokens_used: int = 0,
        per_node_latency: dict[str, int] | None = None,
    ) -> TraceRecord:
        duration_ms = self.elapsed_ms(started_at)
        record = TraceRecord(
            trace_id=trace_id,
            session_id=session_id,
            username=username,
            message=message,
            route=route,
            source=source,
            guardrail_category=guardrail_category,
            guardrail_allowed=guardrail_allowed,
            duration_ms=duration_ms,
            llm_tokens_used=llm_tokens_used,
            per_node_latency=per_node_latency or {},
        )
        try:
            await self._store.save(record)
        except Exception:
            logger.exception("Failed to persist trace %s", trace_id)
        return record

    async def list_traces(self) -> list[TraceRecord]:
        try:
            return await self._store.list_recent(self._trace_limit)
        except Exception:
            logger.exception("Failed to list traces")
            return []
