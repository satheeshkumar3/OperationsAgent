"""GDPR compliance service — handles right-to-erasure and data lifecycle."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class GdprService:
    """Manages GDPR right-to-erasure (Article 17) and data retention policies.

    Features:
      - Right-to-erasure: removes user's conversation, sessions, approvals (anonymized logs remain)
      - Data residency: logs the requested region (advisory; no blocking)
      - Retention: configurable grace period before final deletion
      - Audit trail: records all erasure requests with timestamp and reason
    """

    def __init__(
        self,
        engine: AsyncEngine,
        retention_days: int = 30,
        data_residency_region: str = "",
    ) -> None:
        self._engine = engine
        self._retention_days = retention_days
        self._region = data_residency_region or "unspecified"

    async def request_erasure(
        self,
        username: str,
        reason: str = "User request",
        requested_by: str = "system",
    ) -> dict:
        """Log an erasure request (does NOT immediately delete).

        The user's data enters a grace period (retention_days) before
        final deletion, allowing for backup recovery if requested.

        Returns:
            {"request_id": str, "username": str, "expires_at": ISO-8601 datetime}
        """
        request_id = hashlib.sha256(
            f"{username}:{datetime.now(timezone.utc).isoformat()}".encode()
        ).hexdigest()[:16]

        expires_at = datetime.now(timezone.utc) + timedelta(days=self._retention_days)

        async with self._engine.begin() as conn:
            # Record the erasure request
            await conn.execute(
                text("""
                    INSERT INTO gdpr_erasure_requests
                    (request_id, username, reason, requested_by, expires_at, created_at)
                    VALUES (:id, :user, :reason, :by, :expires, NOW())
                """),
                {
                    "id": request_id,
                    "user": username,
                    "reason": reason,
                    "by": requested_by,
                    "expires": expires_at,
                },
            )

            # Mark all user sessions as "flagged for deletion"
            await conn.execute(
                text("""
                    UPDATE conversation_turns
                    SET is_gdpr_deleted = TRUE
                    WHERE session_id IN (
                        SELECT session_id FROM conversation_turns
                        WHERE username = :user AND is_gdpr_deleted = FALSE
                    )
                """),
                {"user": username},
            )

            logger.info(
                "GDPR erasure request created: request_id=%s username=%s expires_at=%s",
                request_id,
                username,
                expires_at.isoformat(),
            )

        return {
            "request_id": request_id,
            "username": username,
            "expires_at": expires_at.isoformat(),
            "grace_period_days": self._retention_days,
        }

    async def execute_erasure(self, username: str) -> dict:
        """Permanently delete all user data after grace period expires.

        Deletes:
          - All conversation_turns (but leaves audit trails)
          - All approval_requests
          - All feedback_ratings
          - Flags in security_events as anonymized

        Preserves (for compliance):
          - security_events (hash only, never raw text)
          - agent_traces (for legal holds)
          - gdpr_erasure_requests (audit trail)
        """
        async with self._engine.begin() as conn:
            # Soft-delete conversation turns
            result = await conn.execute(
                text("""
                    DELETE FROM conversation_turns
                    WHERE username = :user AND is_gdpr_deleted = TRUE
                """),
                {"user": username},
            )
            turns_deleted = result.rowcount

            # Soft-delete approval requests
            result = await conn.execute(
                text("""
                    DELETE FROM approval_requests
                    WHERE requested_by = :user OR decided_by = :user
                """),
                {"user": username},
            )
            approvals_deleted = result.rowcount

            # Delete feedback
            result = await conn.execute(
                text("""
                    DELETE FROM feedback_ratings
                    WHERE username = :user
                """),
                {"user": username},
            )
            feedback_deleted = result.rowcount

            # Anonymize security events (already hashed, so just mark as anonymized)
            result = await conn.execute(
                text("""
                    UPDATE security_events
                    SET username = 'GDPR_DELETED'
                    WHERE username = :user
                """),
                {"user": username},
            )
            security_anonymized = result.rowcount

            # Mark erasure request as executed
            await conn.execute(
                text("""
                    UPDATE gdpr_erasure_requests
                    SET executed_at = NOW()
                    WHERE username = :user AND executed_at IS NULL
                """),
                {"user": username},
            )

            logger.warning(
                "GDPR erasure executed: username=%s "
                "turns_deleted=%d approvals_deleted=%d feedback_deleted=%d security_anonymized=%d",
                username,
                turns_deleted,
                approvals_deleted,
                feedback_deleted,
                security_anonymized,
            )

        return {
            "username": username,
            "conversation_turns_deleted": turns_deleted,
            "approval_requests_deleted": approvals_deleted,
            "feedback_deleted": feedback_deleted,
            "security_events_anonymized": security_anonymized,
        }

    async def cleanup_expired_requests(self) -> int:
        """Cleanup helper: execute erasure for all requests past grace period.

        Called by retention service daily.

        Returns:
            Number of users cleaned up.
        """
        async with self._engine.begin() as conn:
            result = await conn.execute(
                text("""
                    SELECT DISTINCT username
                    FROM gdpr_erasure_requests
                    WHERE executed_at IS NULL
                      AND expires_at <= NOW()
                """),
            )
            expired = [row[0] for row in result.fetchall()]

        count = 0
        for username in expired:
            await self.execute_erasure(username)
            count += 1

        if count > 0:
            logger.info("GDPR: cleaned up %d expired erasure requests", count)

        return count

    async def create_schema(self) -> None:
        """Create GDPR-related tables (idempotent)."""
        async with self._engine.begin() as conn:
            await conn.execute(
                text("""
                    CREATE TABLE IF NOT EXISTS gdpr_erasure_requests (
                        request_id       TEXT PRIMARY KEY,
                        username         TEXT NOT NULL,
                        reason           TEXT NOT NULL DEFAULT 'User request',
                        requested_by     TEXT NOT NULL DEFAULT 'system',
                        created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        expires_at       TIMESTAMPTZ NOT NULL,
                        executed_at      TIMESTAMPTZ,
                        FOREIGN KEY (username) REFERENCES users(username)
                    );
                    CREATE INDEX IF NOT EXISTS gdpr_requests_username_idx
                        ON gdpr_erasure_requests (username);
                    CREATE INDEX IF NOT EXISTS gdpr_requests_expires_idx
                        ON gdpr_erasure_requests (expires_at);
                """),
            )

            # Add is_gdpr_deleted column to conversation_turns if not exists
            await conn.execute(
                text("""
                    ALTER TABLE conversation_turns
                    ADD COLUMN IF NOT EXISTS is_gdpr_deleted BOOLEAN DEFAULT FALSE;
                    CREATE INDEX IF NOT EXISTS conversation_turns_gdpr_idx
                        ON conversation_turns (is_gdpr_deleted);
                """),
            )

        logger.info("GDPR schema initialized ✓")

    async def get_erasure_status(self, username: str) -> dict:
        """Get the status of a user's erasure request."""
        async with self._engine.begin() as conn:
            result = await conn.execute(
                text("""
                    SELECT request_id, created_at, expires_at, executed_at
                    FROM gdpr_erasure_requests
                    WHERE username = :user
                    ORDER BY created_at DESC
                    LIMIT 1
                """),
                {"user": username},
            )
            row = result.fetchone()

        if not row:
            return {"status": "not_requested", "username": username}

        request_id, created_at, expires_at, executed_at = row

        status_str = "executed" if executed_at else "pending"
        return {
            "status": status_str,
            "username": username,
            "request_id": request_id,
            "created_at": created_at.isoformat() if created_at else None,
            "expires_at": expires_at.isoformat() if expires_at else None,
            "executed_at": executed_at.isoformat() if executed_at else None,
        }
