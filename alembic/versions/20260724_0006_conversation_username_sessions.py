"""Add username to conversation_turns for per-user session listing.

Revision ID: 0006
Revises: 0005
Create Date: 2026-07-24
"""
from alembic import op
import sqlalchemy as sa

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Add username column — nullable so existing rows aren't broken
    op.execute("""
        ALTER TABLE conversation_turns
        ADD COLUMN IF NOT EXISTS username TEXT
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS conversation_turns_username_idx
        ON conversation_turns (username, session_id)
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS conversation_turns_username_idx")
    op.execute("ALTER TABLE conversation_turns DROP COLUMN IF EXISTS username")
