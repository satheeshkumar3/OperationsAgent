"""Add prompt_configs and prompt_config_history tables

Revision ID: 0004
Revises: 0003
Create Date: 2026-07-23
"""
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS prompt_configs (
            key         TEXT PRIMARY KEY,
            content     TEXT NOT NULL,
            version     INT  NOT NULL DEFAULT 1,
            updated_by  TEXT NOT NULL DEFAULT 'system',
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)

    op.execute("""
        CREATE TABLE IF NOT EXISTS prompt_config_history (
            id          BIGSERIAL PRIMARY KEY,
            key         TEXT NOT NULL,
            content     TEXT NOT NULL,
            version     INT  NOT NULL,
            updated_by  TEXT NOT NULL,
            updated_at  TIMESTAMPTZ NOT NULL,
            archived_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS prompt_config_history_key_version_idx ON prompt_config_history (key, version DESC)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS prompt_config_history")
    op.execute("DROP TABLE IF EXISTS prompt_configs")
