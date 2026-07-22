"""Add feedback_ratings, blocked_patterns, security_events tables

Revision ID: 0003
Revises: 0002
Create Date: 2026-07-22
"""
from alembic import op
import sqlalchemy as sa

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS feedback_ratings (
            id          BIGSERIAL PRIMARY KEY,
            trace_id    TEXT,
            session_id  TEXT,
            username    TEXT NOT NULL REFERENCES users(username),
            rating      SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
            comment     TEXT,
            route       TEXT,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS feedback_ratings_username_idx ON feedback_ratings (username)")
    op.execute("CREATE INDEX IF NOT EXISTS feedback_ratings_trace_idx ON feedback_ratings (trace_id)")

    op.execute("""
        CREATE TABLE IF NOT EXISTS blocked_patterns (
            id          SERIAL PRIMARY KEY,
            pattern     TEXT NOT NULL,
            category    TEXT NOT NULL DEFAULT 'custom',
            is_regex    BOOLEAN NOT NULL DEFAULT false,
            is_active   BOOLEAN NOT NULL DEFAULT true,
            created_by  TEXT NOT NULL,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)

    op.execute("""
        CREATE TABLE IF NOT EXISTS security_events (
            id           BIGSERIAL PRIMARY KEY,
            occurred_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            username     TEXT,
            message_hash TEXT,
            category     TEXT NOT NULL,
            layer        TEXT NOT NULL DEFAULT 'guardrail',
            confidence   FLOAT NOT NULL DEFAULT 1.0,
            blocked      BOOLEAN NOT NULL DEFAULT false,
            flagged      BOOLEAN NOT NULL DEFAULT false,
            session_id   TEXT
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS security_events_occurred_idx ON security_events (occurred_at DESC)")
    op.execute("CREATE INDEX IF NOT EXISTS security_events_username_idx ON security_events (username)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS security_events")
    op.execute("DROP TABLE IF EXISTS blocked_patterns")
    op.execute("DROP TABLE IF EXISTS feedback_ratings")
