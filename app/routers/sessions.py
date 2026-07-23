from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import text

from app.models import ConversationTurn, UserRecord
from app.security.dependencies import require_scopes
from app.security.scopes import CHAT_BASIC

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])


class SessionSummary(BaseModel):
    session_id: str
    message_count: int
    last_message: str
    last_message_at: str


@router.get("", response_model=list[SessionSummary])
async def list_sessions(
    request: Request,
    limit: int = 20,
    user: UserRecord = Depends(require_scopes(CHAT_BASIC)),
) -> list[SessionSummary]:
    """Return the user's most recent sessions with a preview of the last message."""
    engine = request.app.state.persistence.engine
    async with engine.connect() as conn:
        rows = await conn.execute(
            text("""
                SELECT
                    session_id,
                    COUNT(*) AS message_count,
                    (SELECT message FROM conversation_turns t2
                     WHERE t2.session_id = ct.session_id
                     ORDER BY id DESC LIMIT 1) AS last_message,
                    MAX(created_at) AS last_message_at
                FROM conversation_turns ct
                WHERE username = :username
                GROUP BY session_id
                ORDER BY last_message_at DESC
                LIMIT :limit
            """),
            {"username": user.username, "limit": min(limit, 50)},
        )
        return [
            SessionSummary(
                session_id=r.session_id,
                message_count=r.message_count,
                last_message=(r.last_message or "")[:80],
                last_message_at=r.last_message_at.isoformat() if r.last_message_at else "",
            )
            for r in rows.fetchall()
        ]


@router.get("/{session_id}/history", response_model=list[ConversationTurn])
async def get_session_history(
    session_id: str,
    request: Request,
    limit: int = 50,
    user: UserRecord = Depends(require_scopes(CHAT_BASIC)),
) -> list[ConversationTurn]:
    """Return the conversation history for a session. Only returns sessions owned by the caller."""
    engine = request.app.state.persistence.engine
    async with engine.connect() as conn:
        rows = await conn.execute(
            text("""
                SELECT role, message FROM (
                    SELECT id, role, message
                    FROM conversation_turns
                    WHERE session_id = :session_id AND username = :username
                    ORDER BY id DESC
                    LIMIT :limit
                ) sub ORDER BY id ASC
            """),
            {"session_id": session_id, "username": user.username, "limit": min(limit, 100)},
        )
        return [ConversationTurn(role=r.role, message=r.message) for r in rows.fetchall()]
