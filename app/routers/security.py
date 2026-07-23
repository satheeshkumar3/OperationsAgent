from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy import text

from app.models import UserRecord
from app.security.dependencies import require_scopes
from app.security.scopes import ADMIN

router = APIRouter(prefix="/api/v1/security", tags=["security"])


class BlockedPattern(BaseModel):
    id: int
    pattern: str
    category: str
    is_regex: bool
    is_active: bool
    created_by: str


class BlockedPatternCreate(BaseModel):
    pattern: str
    category: str
    is_regex: bool = False


class SecurityEvent(BaseModel):
    id: int
    occurred_at: str
    username: str
    category: str
    layer: str
    confidence: float | None
    blocked: bool
    flagged: bool
    session_id: str | None


@router.get("/events", response_model=list[SecurityEvent])
async def list_security_events(
    request: Request,
    limit: int = 100,
    blocked: bool | None = None,
    flagged: bool | None = None,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> list[SecurityEvent]:
    """List recent security events. Filter by blocked=true or flagged=true. Admin only."""
    where_clauses = []
    params: dict = {"limit": min(limit, 500)}
    if blocked is not None:
        where_clauses.append("blocked = :blocked")
        params["blocked"] = blocked
    if flagged is not None:
        where_clauses.append("flagged = :flagged")
        params["flagged"] = flagged
    where = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    engine = request.app.state.persistence.engine
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(f"""
                SELECT id, occurred_at, username, category, layer,
                       confidence, blocked, flagged, session_id
                FROM security_events
                {where}
                ORDER BY occurred_at DESC
                LIMIT :limit
            """),
            params,
        )
        return [
            SecurityEvent(
                id=r.id,
                occurred_at=r.occurred_at.isoformat(),
                username=r.username,
                category=r.category,
                layer=r.layer,
                confidence=r.confidence,
                blocked=r.blocked,
                flagged=r.flagged,
                session_id=r.session_id,
            )
            for r in rows.fetchall()
        ]


@router.get("/blocklist", response_model=list[BlockedPattern])
async def list_blocked_patterns(
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> list[BlockedPattern]:
    """List all dynamic blocked patterns."""
    engine = request.app.state.persistence.engine
    async with engine.connect() as conn:
        rows = await conn.execute(
            text("SELECT id, pattern, category, is_regex, is_active, created_by FROM blocked_patterns ORDER BY id DESC")
        )
        return [BlockedPattern(**dict(r._mapping)) for r in rows.fetchall()]


@router.post("/blocklist", response_model=BlockedPattern, status_code=status.HTTP_201_CREATED)
async def add_blocked_pattern(
    body: BlockedPatternCreate,
    request: Request,
    user: UserRecord = Depends(require_scopes(ADMIN)),
) -> BlockedPattern:
    """Add a new dynamic blocked pattern. Takes effect on next guardrail reload."""
    engine = request.app.state.persistence.engine
    async with engine.begin() as conn:
        result = await conn.execute(
            text("""
                INSERT INTO blocked_patterns (pattern, category, is_regex, created_by)
                VALUES (:pattern, :category, :is_regex, :created_by)
                RETURNING id, pattern, category, is_regex, is_active, created_by
            """),
            {**body.model_dump(), "created_by": user.username},
        )
        row = result.fetchone()

    # Reload blocklist into guardrail immediately
    await request.app.state.guardrail_service.initialize()
    return BlockedPattern(**dict(row._mapping))


@router.delete("/blocklist/{pattern_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def delete_blocked_pattern(
    pattern_id: int,
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> None:
    """Deactivate a blocked pattern (soft delete)."""
    engine = request.app.state.persistence.engine
    async with engine.begin() as conn:
        result = await conn.execute(
            text("UPDATE blocked_patterns SET is_active = FALSE WHERE id = :id"),
            {"id": pattern_id},
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Pattern not found.")
    await request.app.state.guardrail_service.initialize()
