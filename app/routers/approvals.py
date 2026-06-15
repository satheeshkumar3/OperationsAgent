from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.approval.models import (
    ApprovalDecisionRequest,
    ApprovalExecuteResult,
    ApprovalRecord,
    ApprovalSummary,
)
from app.approval.service import ApprovalError, ApprovalService
from app.exceptions import BackendServiceError
from app.models import UserRecord
from app.security.dependencies import require_scopes
from app.security.scopes import APPROVAL_READ, APPROVAL_WRITE

router = APIRouter(prefix="/api/v1/approvals", tags=["approvals"])


def _approval_service(request: Request) -> ApprovalService:
    return request.app.state.approval_service


@router.get("", response_model=list[ApprovalSummary])
async def list_approvals(
    service: ApprovalService = Depends(_approval_service),
    _user: UserRecord = Depends(require_scopes(APPROVAL_READ)),
) -> list[ApprovalSummary]:
    records = await service.list_all(limit=200)
    return [ApprovalSummary(**r.model_dump()) for r in records]


@router.get("/pending", response_model=list[ApprovalSummary])
async def list_pending_approvals(
    service: ApprovalService = Depends(_approval_service),
    _user: UserRecord = Depends(require_scopes(APPROVAL_READ)),
) -> list[ApprovalSummary]:
    records = await service.list_pending()
    return [ApprovalSummary(**r.model_dump()) for r in records]


@router.get("/{approval_id}", response_model=ApprovalRecord)
async def get_approval(
    approval_id: UUID,
    service: ApprovalService = Depends(_approval_service),
    _user: UserRecord = Depends(require_scopes(APPROVAL_READ)),
) -> ApprovalRecord:
    record = await service.get(str(approval_id))
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Approval not found.")
    return record


@router.post("/{approval_id}/approve", response_model=ApprovalRecord)
async def approve_action(
    approval_id: UUID,
    body: ApprovalDecisionRequest = ApprovalDecisionRequest(),
    service: ApprovalService = Depends(_approval_service),
    user: UserRecord = Depends(require_scopes(APPROVAL_WRITE)),
) -> ApprovalRecord:
    try:
        return await service.approve(str(approval_id), approved_by=user.username, reason=body.reason)
    except ApprovalError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{approval_id}/reject", response_model=ApprovalRecord)
async def reject_action(
    approval_id: UUID,
    body: ApprovalDecisionRequest = ApprovalDecisionRequest(),
    service: ApprovalService = Depends(_approval_service),
    user: UserRecord = Depends(require_scopes(APPROVAL_WRITE)),
) -> ApprovalRecord:
    try:
        return await service.reject(str(approval_id), rejected_by=user.username, reason=body.reason)
    except ApprovalError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{approval_id}/cancel", response_model=ApprovalRecord)
async def cancel_action(
    approval_id: UUID,
    service: ApprovalService = Depends(_approval_service),
    user: UserRecord = Depends(require_scopes(APPROVAL_WRITE)),
) -> ApprovalRecord:
    try:
        return await service.cancel(str(approval_id), cancelled_by=user.username)
    except ApprovalError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{approval_id}/execute", response_model=ApprovalExecuteResult)
async def execute_action(
    approval_id: UUID,
    service: ApprovalService = Depends(_approval_service),
    user: UserRecord = Depends(require_scopes(APPROVAL_WRITE)),
) -> ApprovalExecuteResult:
    """Execute an already-APPROVED action against the backend."""
    try:
        return await service.execute(str(approval_id), executed_by=user.username)
    except ApprovalError as exc:
        if exc.__cause__ and isinstance(exc.__cause__, BackendServiceError):
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
