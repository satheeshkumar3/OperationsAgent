from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from app.approval.models import (
    ApprovalExecuteResult,
    ApprovalRecord,
    ApprovalStatus,
)
from app.approval.store import ApprovalStore

logger = logging.getLogger(__name__)


class ApprovalError(Exception):
    """Raised when a state-transition is invalid."""


class ApprovalService:
    def __init__(
        self,
        store: ApprovalStore,
        action_registry: dict,   # action_name → ActionTool instance (injected later)
        notification_service=None,
    ) -> None:
        self._store = store
        self._action_registry = action_registry
        self._notifier = notification_service

    async def get(self, approval_id: str) -> ApprovalRecord | None:
        return await self._store.get(approval_id)

    async def list_pending(self) -> list[ApprovalRecord]:
        return await self._store.list_by_status(ApprovalStatus.PENDING)

    async def list_all(self, limit: int = 100) -> list[ApprovalRecord]:
        return await self._store.list_all(limit=limit)

    async def request(
        self,
        action: str,
        params: dict[str, str],
        reason: str,
        requested_by: str,
    ) -> ApprovalRecord:
        """Create and persist a new PENDING approval request."""
        record = ApprovalRecord(
            id=str(uuid.uuid4()),
            action=action,
            params=params,
            reason=reason,
            requested_by=requested_by,
            requested_at=datetime.now(tz=timezone.utc),
            status=ApprovalStatus.PENDING,
        )
        await self._store.save(record)
        logger.info(
            "Approval requested: id=%s action=%s by=%s",
            record.id, action, requested_by,
        )
        if self._notifier is not None:
            await self._notifier.notify_approval_pending(
                approval_id=record.id,
                action=action,
                reason=reason,
                requested_by=requested_by,
            )
        return record

    async def approve(
        self,
        approval_id: str,
        approved_by: str,
        reason: str | None = None,
    ) -> ApprovalRecord:
        record = await self._require(approval_id)
        if record.status != ApprovalStatus.PENDING:
            raise ApprovalError(
                f"Cannot approve approval {approval_id!r}: "
                f"current status is {record.status.value!r}."
            )
        record = record.model_copy(update={
            "status": ApprovalStatus.APPROVED,
            "decided_by": approved_by,
            "decided_at": datetime.now(tz=timezone.utc),
            "decision_reason": reason,
        })
        await self._store.save(record)
        logger.info("Approval approved: id=%s by=%s", approval_id, approved_by)
        return record

    async def reject(
        self,
        approval_id: str,
        rejected_by: str,
        reason: str | None = None,
    ) -> ApprovalRecord:
        record = await self._require(approval_id)
        if record.status != ApprovalStatus.PENDING:
            raise ApprovalError(
                f"Cannot reject approval {approval_id!r}: "
                f"current status is {record.status.value!r}."
            )
        record = record.model_copy(update={
            "status": ApprovalStatus.REJECTED,
            "decided_by": rejected_by,
            "decided_at": datetime.now(tz=timezone.utc),
            "decision_reason": reason,
        })
        await self._store.save(record)
        logger.info("Approval rejected: id=%s by=%s", approval_id, rejected_by)
        return record

    async def cancel(self, approval_id: str, cancelled_by: str) -> ApprovalRecord:
        record = await self._require(approval_id)
        if record.status not in (ApprovalStatus.PENDING, ApprovalStatus.APPROVED):
            raise ApprovalError(
                f"Cannot cancel approval {approval_id!r}: "
                f"current status is {record.status.value!r}."
            )
        record = record.model_copy(update={
            "status": ApprovalStatus.CANCELLED,
            "decided_by": cancelled_by,
            "decided_at": datetime.now(tz=timezone.utc),
        })
        await self._store.save(record)
        logger.info("Approval cancelled: id=%s by=%s", approval_id, cancelled_by)
        return record

    async def execute(
        self, approval_id: str, executed_by: str
    ) -> ApprovalExecuteResult:
        """Execute an APPROVED action by delegating to the registered tool."""
        record = await self._require(approval_id)
        if record.status != ApprovalStatus.APPROVED:
            raise ApprovalError(
                f"Cannot execute approval {approval_id!r}: "
                f"status must be 'approved', got {record.status.value!r}."
            )

        tool = self._action_registry.get(record.action)
        if tool is None:
            raise ApprovalError(
                f"No action tool registered for action {record.action!r}."
            )

        logger.info(
            "Executing approved action: id=%s action=%s params=%s by=%s",
            approval_id, record.action, record.params, executed_by,
        )
        try:
            result_msg = await tool.execute(record.params)
        except Exception as exc:  # noqa: BLE001
            logger.error("Action execution failed: id=%s error=%s", approval_id, exc)
            raise ApprovalError(
                f"Execution of {record.action!r} failed: {exc}"
            ) from exc

        record = record.model_copy(update={
            "status": ApprovalStatus.EXECUTED,
            "executed_at": datetime.now(tz=timezone.utc),
            "execution_result": result_msg,
        })
        await self._store.save(record)
        logger.info("Action executed successfully: id=%s result=%s", approval_id, result_msg)

        return ApprovalExecuteResult(
            approval_id=approval_id,
            status=ApprovalStatus.EXECUTED,
            execution_result=result_msg,
        )

    async def _require(self, approval_id: str) -> ApprovalRecord:
        record = await self._store.get(approval_id)
        if record is None:
            raise ApprovalError(f"Approval {approval_id!r} not found.")
        return record
