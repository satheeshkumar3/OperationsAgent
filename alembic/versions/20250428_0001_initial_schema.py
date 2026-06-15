"""Initial schema — all tables from Phases 1-4.

Revision ID: 0001
Revises:     (none)
Create Date: 2025-04-28

Tables created
--------------
  conversation_turns  — Phase 1 persistent memory
  users               — Phase 2 auth
  approval_requests   — Phase 4 human-in-the-loop approval flow
  knowledge_chunks    — Phase 3 vector RAG  (requires pgvector extension)
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers used by Alembic
revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── pgvector extension (Phase 3) ─────────────────────────────────────────
    # CREATE EXTENSION is idempotent with IF NOT EXISTS.
    # Requires superuser or the pg_extension_owner role.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    # ── Phase 1: conversation_turns ──────────────────────────────────────────
    op.create_table(
        "conversation_turns",
        sa.Column("id",         sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.Text(),        nullable=False),
        sa.Column("role",       sa.Text(),        nullable=False),
        sa.Column("message",    sa.Text(),        nullable=False),
        sa.Column("created_at", sa.TIMESTAMP(timezone=True),
                  nullable=False, server_default=sa.text("NOW()")),
        sa.CheckConstraint("role IN ('user', 'agent')", name="ck_conversation_turns_role"),
    )
    op.create_index(
        "conversation_turns_session_idx",
        "conversation_turns",
        ["session_id", "id"],
    )

    # ── Phase 2: users ───────────────────────────────────────────────────────
    op.create_table(
        "users",
        sa.Column("username",      sa.Text(),    primary_key=True),
        sa.Column("password_hash", sa.Text(),    nullable=False),
        sa.Column("scopes",        postgresql.ARRAY(sa.Text()), nullable=False,
                  server_default=sa.text("'{}'")),
        sa.Column("is_active",     sa.Boolean(), nullable=False, server_default=sa.text("TRUE")),
        sa.Column("created_at",    sa.TIMESTAMP(timezone=True),
                  nullable=False,  server_default=sa.text("NOW()")),
    )

    # ── Phase 3: knowledge_chunks ─────────────────────────────────────────────
    # The vector column type is provided by pgvector; we use raw DDL so Alembic
    # doesn't need the pgvector SQLAlchemy type installed at migration time.
    op.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            id           BIGSERIAL PRIMARY KEY,
            source       TEXT NOT NULL,
            chunk_index  INT  NOT NULL,
            chunk_hash   TEXT NOT NULL,
            chunk_text   TEXT NOT NULL,
            embedding    vector(128),
            created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (source, chunk_index)
        );
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS knowledge_chunks_hash_idx
            ON knowledge_chunks (chunk_hash);
    """)

    # ── Phase 4: approval_requests ───────────────────────────────────────────
    op.create_table(
        "approval_requests",
        sa.Column("id",               sa.Text(),    primary_key=True),
        sa.Column("action",           sa.Text(),    nullable=False),
        sa.Column("params",           postgresql.JSONB(), nullable=False,
                  server_default=sa.text("'{}'")),
        sa.Column("reason",           sa.Text(),    nullable=False, server_default=sa.text("''")),
        sa.Column("requested_by",     sa.Text(),    nullable=False),
        sa.Column("requested_at",     sa.TIMESTAMP(timezone=True),
                  nullable=False,    server_default=sa.text("NOW()")),
        sa.Column("status",           sa.Text(),    nullable=False,
                  server_default=sa.text("'pending'")),
        sa.Column("decided_by",       sa.Text(),    nullable=True),
        sa.Column("decided_at",       sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("decision_reason",  sa.Text(),    nullable=True),
        sa.Column("executed_at",      sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("execution_result", sa.Text(),    nullable=True),
        sa.CheckConstraint(
            "status IN ('pending','approved','rejected','executed','cancelled')",
            name="ck_approval_requests_status",
        ),
    )
    op.create_index(
        "approval_requests_status_idx",
        "approval_requests",
        ["status", sa.text("requested_at DESC")],
    )


def downgrade() -> None:
    op.drop_table("approval_requests")
    op.execute("DROP TABLE IF EXISTS knowledge_chunks;")
    op.drop_table("users")
    op.drop_table("conversation_turns")
    # Note: we do NOT drop the vector extension — other schemas may use it.
