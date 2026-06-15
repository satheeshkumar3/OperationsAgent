from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    CANCELLED = "cancelled"


class ApprovalRecord(BaseModel):
    """Full approval record — stored in the approval store and returned by the API."""
    id: str
    action: str                      # e.g. "freeze_account"
    params: dict[str, Any] = Field(default_factory=dict)   # e.g. {"account_id": "42"}
    reason: str = ""                 # why the action was requested
    requested_by: str                # username of the requester
    requested_at: datetime
    status: ApprovalStatus = ApprovalStatus.PENDING
    decided_by: str | None = None    # username of the approver / rejecter
    decided_at: datetime | None = None
    decision_reason: str | None = None
    executed_at: datetime | None = None
    execution_result: str | None = None   # short outcome message


class ApprovalDecisionRequest(BaseModel):
    """Body sent to /approve or /reject."""
    reason: str | None = Field(default=None, max_length=1000)


class ApprovalExecuteResult(BaseModel):
    """Returned by POST /approvals/{id}/execute."""
    approval_id: str
    status: ApprovalStatus
    execution_result: str


class ApprovalSummary(BaseModel):
    """Lightweight view used in list responses."""
    id: str
    action: str
    params: dict[str, str]
    requested_by: str
    requested_at: datetime
    status: ApprovalStatus
    decided_by: str | None = None
