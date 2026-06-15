"""GDPR compliance endpoints — right-to-erasure (Article 17)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from app.models import UserRecord
from app.security.dependencies import require_scopes
from app.security.scopes import ADMIN

router = APIRouter(prefix="/api/v1/gdpr", tags=["GDPR"])


def get_gdpr_service(request: Request):
    """Dependency injection for GDPR service."""
    return request.app.state.gdpr_service


class ErasureRequest(BaseModel):
    """Request to initiate right-to-erasure for a user."""

    username: str
    reason: str = "User request"


class ErasureResponse(BaseModel):
    """Confirmation of erasure request."""

    request_id: str
    username: str
    grace_period_days: int
    expires_at: str


class ErasureExecutionResponse(BaseModel):
    """Confirmation of erasure execution."""

    username: str
    conversation_turns_deleted: int
    approval_requests_deleted: int
    feedback_deleted: int
    security_events_anonymized: int


@router.post(
    "/request-erasure",
    response_model=ErasureResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def request_erasure(
    req: ErasureRequest,
    requester: UserRecord = Depends(require_scopes(ADMIN)),
    gdpr_service=Depends(get_gdpr_service),
) -> ErasureResponse:
    """Request right-to-erasure for a user (Article 17, GDPR).

    Initiates a grace period (default 30 days) before data is permanently deleted.
    Allows recovery in case of accidental deletion.

    **Access:** ADMIN scope only.

    **Returns:**
        - `request_id`: Unique identifier for this erasure request
        - `expires_at`: ISO-8601 timestamp when data will be permanently deleted
        - `grace_period_days`: Number of days before execution

    **Note:** Data deletion is NOT immediate. The grace period allows for:
      - Backup recovery if needed
      - Legal hold placement
      - Compliance verification
    """
    result = await gdpr_service.request_erasure(
        username=req.username,
        reason=req.reason,
        requested_by=requester.username,
    )
    return ErasureResponse(**result)


@router.post(
    "/execute-erasure/{username}",
    response_model=ErasureExecutionResponse,
    status_code=status.HTTP_200_OK,
)
async def execute_erasure(
    username: str,
    requester: UserRecord = Depends(require_scopes(ADMIN)),
    gdpr_service=Depends(get_gdpr_service),
) -> ErasureExecutionResponse:
    """Permanently delete user data (after grace period or force-delete).

    **DESTRUCTIVE** — This endpoint permanently removes:
      - All conversation history
      - All approval requests
      - All feedback ratings
      - Anonymizes security events

    **Preserved for compliance:**
      - Security events (anonymized, hash-only)
      - Agent traces (for legal holds)
      - GDPR request audit trail

    **Access:** ADMIN scope only.

    **Precondition:** Either:
      1. Grace period has expired (30 days since request), OR
      2. Admin explicitly calls this endpoint (force delete)

    **Returns:** Summary of deleted rows.
    """
    result = await gdpr_service.execute_erasure(username)
    return ErasureExecutionResponse(**result)


@router.get("/erasure-status/{username}")
async def get_erasure_status(
    username: str,
    requester: UserRecord = Depends(require_scopes(ADMIN)),
    gdpr_service=Depends(get_gdpr_service),
):
    """Check the status of a user's erasure request.

    **Returns:**
      - `request_id`: Unique identifier (if request exists)
      - `created_at`: When the request was created
      - `expires_at`: When the grace period ends
      - `executed_at`: When data was actually deleted (if executed)
      - `status`: "pending" | "executed" | "not_requested"
    """
    result = await gdpr_service.get_erasure_status(username)
    return result
