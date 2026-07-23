"""Add kyc_status to customer_profile and create dispute table

Revision ID: 0005
Revises: 0004
Create Date: 2026-07-24
"""
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # kyc_status on customer_profile (Java entity CustomerProfile)
    op.execute("""
        ALTER TABLE customer_profile
            ADD COLUMN IF NOT EXISTS kyc_status VARCHAR(30) NOT NULL DEFAULT 'PENDING'
    """)

    # dispute table (Java entity Dispute)
    op.execute("""
        CREATE TABLE IF NOT EXISTS dispute (
            id           BIGSERIAL PRIMARY KEY,
            tenant_id    UUID         NOT NULL,
            customer_id  BIGINT       NOT NULL,
            account_id   BIGINT,
            amount       NUMERIC(19,4) NOT NULL,
            description  VARCHAR(500) NOT NULL,
            status       VARCHAR(20)  NOT NULL DEFAULT 'OPEN',
            resolution   VARCHAR(200),
            created_at   TIMESTAMPTZ  NOT NULL DEFAULT now(),
            updated_at   TIMESTAMPTZ  NOT NULL DEFAULT now()
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS idx_dispute_customer_id ON dispute(customer_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_dispute_status      ON dispute(status)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_dispute_tenant_id   ON dispute(tenant_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS dispute")
    op.execute("ALTER TABLE customer_profile DROP COLUMN IF EXISTS kyc_status")
