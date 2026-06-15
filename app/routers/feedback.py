from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import text

from app.models import UserRecord
from app.security.dependencies import require_scopes
from app.security.scopes import ADMIN, CHAT_BASIC

router = APIRouter(prefix="/api/v1/feedback", tags=["feedback"])


class FeedbackRequest(BaseModel):
    trace_id: str = Field(..., description="trace_id from the AgentChatResponse")
    rating:   int  = Field(..., ge=-1, le=1, description="1 = thumbs up, -1 = thumbs down")
    comment:  str  = Field(default="", max_length=1000)


class FeedbackResponse(BaseModel):
    id:        int
    trace_id:  str
    rating:    int
    comment:   str
    created_at: str


class FeedbackSummary(BaseModel):
    total:      int
    thumbs_up:  int
    thumbs_down: int
    acceptance_rate: float   # thumbs_up / total


@router.post("", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    body: FeedbackRequest,
    request: Request,
    user: UserRecord = Depends(require_scopes(CHAT_BASIC)),
) -> FeedbackResponse:
    """Submit thumbs up (rating=1) or thumbs down (rating=-1) for an agent reply.

    Use the ``trace_id`` from the AgentChatResponse to link feedback to the
    specific request. Multiple ratings per trace_id are allowed (e.g. revised opinion).
    """
    if body.rating not in (-1, 1):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="rating must be 1 (thumbs up) or -1 (thumbs down)",
        )

    engine = request.app.state.persistence.engine

    async with engine.begin() as conn:
        # Resolve route from trace if available
        try:
            trace_row = await conn.execute(
                text("SELECT route, session_id FROM agent_traces WHERE trace_id = :tid LIMIT 1"),
                {"tid": body.trace_id},
            )
            trace = trace_row.fetchone()
            route      = trace.route      if trace else None
            session_id = trace.session_id if trace else None
        except Exception:
            route      = None
            session_id = None

        result = await conn.execute(
            text("""
                INSERT INTO feedback_ratings
                    (trace_id, session_id, username, rating, comment, route)
                VALUES
                    (:trace_id, :session_id, :username, :rating, :comment, :route)
                RETURNING id, trace_id, rating, comment, created_at
            """),
            {
                "trace_id":   body.trace_id,
                "session_id": session_id,
                "username":   user.username,
                "rating":     body.rating,
                "comment":    body.comment,
                "route":      route,
            },
        )
        row = result.fetchone()

    # Record Prometheus metric if metrics are enabled
    metrics = getattr(request.app.state, "agent_metrics", None)
    if metrics and hasattr(metrics, "record_feedback"):
        metrics.record_feedback(rating=body.rating, route=route or "unknown")

    return FeedbackResponse(
        id=row.id,
        trace_id=row.trace_id,
        rating=row.rating,
        comment=row.comment,
        created_at=row.created_at.isoformat(),
    )


@router.get("/summary", response_model=FeedbackSummary)
async def feedback_summary(
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> FeedbackSummary:
    """Return aggregated feedback stats — acceptance rate and totals. Admin only."""
    engine = request.app.state.persistence.engine
    async with engine.connect() as conn:
        result = await conn.execute(text("""
            SELECT
                COUNT(*)                              AS total,
                SUM(CASE WHEN rating = 1  THEN 1 ELSE 0 END) AS thumbs_up,
                SUM(CASE WHEN rating = -1 THEN 1 ELSE 0 END) AS thumbs_down
            FROM feedback_ratings
        """))
        row = result.fetchone()

    total       = int(row.total or 0)
    thumbs_up   = int(row.thumbs_up or 0)
    thumbs_down = int(row.thumbs_down or 0)
    acceptance  = round(thumbs_up / total, 4) if total else 0.0

    return FeedbackSummary(
        total=total,
        thumbs_up=thumbs_up,
        thumbs_down=thumbs_down,
        acceptance_rate=acceptance,
    )


@router.get("", response_model=list[FeedbackResponse])
async def list_feedback(
    request: Request,
    limit: int = 100,
    rating: int | None = None,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> list[FeedbackResponse]:
    """List recent feedback entries. Optional filter by rating (1 or -1). Admin only."""
    engine = request.app.state.persistence.engine
    where  = "WHERE rating = :rating" if rating is not None else ""
    async with engine.connect() as conn:
        result = await conn.execute(
            text(f"""
                SELECT id, trace_id, rating, comment, created_at
                FROM   feedback_ratings
                {where}
                ORDER  BY created_at DESC
                LIMIT  :limit
            """),
            {"rating": rating, "limit": min(limit, 500)},
        )
        return [
            FeedbackResponse(
                id=r.id, trace_id=r.trace_id, rating=r.rating,
                comment=r.comment or "", created_at=r.created_at.isoformat(),
            )
            for r in result.fetchall()
        ]
