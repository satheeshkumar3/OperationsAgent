from __future__ import annotations

import json
import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.models import TraceRecord

logger = logging.getLogger(__name__)

TRACES_DDL = """
CREATE TABLE IF NOT EXISTS agent_traces (
    trace_id           TEXT PRIMARY KEY,
    session_id         TEXT NOT NULL,
    username           TEXT NOT NULL DEFAULT 'anonymous',
    message            TEXT NOT NULL,
    route              TEXT NOT NULL,
    source             TEXT NOT NULL,
    guardrail_category TEXT NOT NULL,
    guardrail_allowed  BOOLEAN NOT NULL DEFAULT TRUE,
    duration_ms        INTEGER NOT NULL,
    llm_tokens_used    INTEGER NOT NULL DEFAULT 0,
    per_node_latency   JSONB NOT NULL DEFAULT '{}',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""
TRACES_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS agent_traces_session_idx
    ON agent_traces (session_id, created_at DESC);
"""


class PostgresTraceStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def initialize(self) -> None:
        async with self._engine.begin() as conn:
            await conn.execute(text(TRACES_DDL))
            await conn.execute(text(TRACES_INDEX_DDL))
        logger.info("PostgresTraceStore: schema ready")

    async def save(self, record: TraceRecord) -> None:
        sql = text("""
            INSERT INTO agent_traces
                (trace_id, session_id, username, message, route, source,
                 guardrail_category, guardrail_allowed, duration_ms,
                 llm_tokens_used, per_node_latency)
            VALUES
                (:trace_id, :session_id, :username, :message, :route, :source,
                 :guardrail_category, :guardrail_allowed, :duration_ms,
                 :llm_tokens_used, CAST(:per_node_latency AS jsonb))
            ON CONFLICT (trace_id) DO NOTHING
        """)
        async with self._engine.begin() as conn:
            await conn.execute(sql, {
                "trace_id":           record.trace_id,
                "session_id":         record.session_id,
                "username":           record.username,
                "message":            record.message[:2000],
                "route":              record.route,
                "source":             record.source,
                "guardrail_category": record.guardrail_category,
                "guardrail_allowed":  record.guardrail_allowed,
                "duration_ms":        record.duration_ms,
                "llm_tokens_used":    record.llm_tokens_used,
                "per_node_latency":   json.dumps(record.per_node_latency),
            })

    async def list_recent(self, limit: int) -> list[TraceRecord]:
        sql = text("""
            SELECT trace_id, session_id, username, message, route, source,
                   guardrail_category, guardrail_allowed, duration_ms,
                   llm_tokens_used, per_node_latency
            FROM agent_traces
            ORDER BY created_at DESC
            LIMIT :limit
        """)
        async with self._engine.connect() as conn:
            rows = (await conn.execute(sql, {"limit": limit})).mappings().all()
        return [
            TraceRecord(
                trace_id=r["trace_id"],
                session_id=r["session_id"],
                username=r["username"],
                message=r["message"],
                route=r["route"],
                source=r["source"],
                guardrail_category=r["guardrail_category"],
                guardrail_allowed=r["guardrail_allowed"],
                duration_ms=r["duration_ms"],
                llm_tokens_used=r["llm_tokens_used"],
                per_node_latency=r["per_node_latency"] or {},
            )
            for r in rows
        ]
