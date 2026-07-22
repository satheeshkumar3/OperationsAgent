from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.approval.models import ApprovalRecord, ApprovalStatus
from app.approval.store import ApprovalStore

_INSERT = """
INSERT INTO approval_requests
    (id, action, params, reason, requested_by, requested_at,
     status, decided_by, decided_at, decision_reason,
     executed_at, execution_result)
VALUES
    (:id, :action, CAST(:params AS jsonb), :reason, :requested_by, :requested_at,
     :status, :decided_by, :decided_at, :decision_reason,
     :executed_at, :execution_result)
ON CONFLICT (id) DO UPDATE SET
    status           = EXCLUDED.status,
    decided_by       = EXCLUDED.decided_by,
    decided_at       = EXCLUDED.decided_at,
    decision_reason  = EXCLUDED.decision_reason,
    executed_at      = EXCLUDED.executed_at,
    execution_result = EXCLUDED.execution_result;
"""

_SELECT_BY_ID = """
SELECT id, action, params, reason, requested_by, requested_at,
       status, decided_by, decided_at, decision_reason,
       executed_at, execution_result
FROM   approval_requests
WHERE  id = :id;
"""

_SELECT_BY_STATUS = """
SELECT id, action, params, reason, requested_by, requested_at,
       status, decided_by, decided_at, decision_reason,
       executed_at, execution_result
FROM   approval_requests
WHERE  status = :status
ORDER  BY requested_at DESC;
"""

_SELECT_ALL = """
SELECT id, action, params, reason, requested_by, requested_at,
       status, decided_by, decided_at, decision_reason,
       executed_at, execution_result
FROM   approval_requests
ORDER  BY requested_at DESC
LIMIT  :limit;
"""


class PostgresApprovalStore(ApprovalStore):

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def save(self, record: ApprovalRecord) -> None:
        async with self._engine.begin() as conn:
            await conn.execute(
                text(_INSERT),
                {
                    "id": record.id,
                    "action": record.action,
                    "params": json.dumps(record.params),
                    "reason": record.reason,
                    "requested_by": record.requested_by,
                    "requested_at": record.requested_at,
                    "status": record.status.value,
                    "decided_by": record.decided_by,
                    "decided_at": record.decided_at,
                    "decision_reason": record.decision_reason,
                    "executed_at": record.executed_at,
                    "execution_result": record.execution_result,
                },
            )

    async def get(self, approval_id: str) -> ApprovalRecord | None:
        async with self._engine.connect() as conn:
            result = await conn.execute(text(_SELECT_BY_ID), {"id": approval_id})
            row = result.fetchone()
        return _row_to_record(row) if row else None

    async def list_by_status(self, status: ApprovalStatus) -> list[ApprovalRecord]:
        async with self._engine.connect() as conn:
            result = await conn.execute(
                text(_SELECT_BY_STATUS), {"status": status.value}
            )
            rows = result.fetchall()
        return [_row_to_record(r) for r in rows]

    async def list_all(self, limit: int = 100) -> list[ApprovalRecord]:
        async with self._engine.connect() as conn:
            result = await conn.execute(text(_SELECT_ALL), {"limit": limit})
            rows = result.fetchall()
        return [_row_to_record(r) for r in rows]


def _row_to_record(row) -> ApprovalRecord:
    params = row.params
    if isinstance(params, str):
        params = json.loads(params)

    def _ts(val) -> datetime | None:
        if val is None:
            return None
        if isinstance(val, datetime):
            return val
        return datetime.fromisoformat(str(val))

    return ApprovalRecord(
        id=row.id,
        action=row.action,
        params=params or {},
        reason=row.reason or "",
        requested_by=row.requested_by,
        requested_at=_ts(row.requested_at),
        status=ApprovalStatus(row.status),
        decided_by=row.decided_by,
        decided_at=_ts(row.decided_at),
        decision_reason=row.decision_reason,
        executed_at=_ts(row.executed_at),
        execution_result=row.execution_result,
    )
