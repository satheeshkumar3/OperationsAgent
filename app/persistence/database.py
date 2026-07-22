from __future__ import annotations

import logging
import os

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

logger = logging.getLogger(__name__)

TENANTS_DDL = """
CREATE TABLE IF NOT EXISTS tenants (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    slug             TEXT NOT NULL UNIQUE,
    name             TEXT NOT NULL,
    is_active        BOOLEAN NOT NULL DEFAULT TRUE,
    plan             TEXT NOT NULL DEFAULT 'standard',
    llm_model        TEXT,
    llm_provider     TEXT,
    rate_limit       INT  NOT NULL DEFAULT 30,
    java_backend_url TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Default tenant for backward-compat single-tenant operation
INSERT INTO tenants (id, slug, name, plan)
VALUES ('00000000-0000-0000-0000-000000000001', 'default', 'Default Tenant', 'enterprise')
ON CONFLICT (id) DO NOTHING;
"""

TENANTS_MIGRATE_DDL = """
-- Add tenant_id to every table that needs isolation.
-- Uses DEFAULT so existing rows migrate to the default tenant automatically.

ALTER TABLE users              ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES tenants(id);
ALTER TABLE conversation_turns ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES tenants(id);
ALTER TABLE approval_requests  ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES tenants(id);
ALTER TABLE agent_traces        ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES tenants(id);
ALTER TABLE security_events    ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES tenants(id);
ALTER TABLE feedback_ratings   ADD COLUMN IF NOT EXISTS tenant_id UUID NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES tenants(id);
ALTER TABLE prompt_configs     ADD COLUMN IF NOT EXISTS tenant_id UUID
    REFERENCES tenants(id);
ALTER TABLE blocked_patterns   ADD COLUMN IF NOT EXISTS tenant_id UUID
    REFERENCES tenants(id);
ALTER TABLE prompt_config_history ADD COLUMN IF NOT EXISTS tenant_id UUID
    REFERENCES tenants(id);

CREATE INDEX IF NOT EXISTS users_tenant_idx              ON users              (tenant_id);
CREATE INDEX IF NOT EXISTS conversation_turns_tenant_idx ON conversation_turns (tenant_id);
CREATE INDEX IF NOT EXISTS approval_requests_tenant_idx  ON approval_requests  (tenant_id);
CREATE INDEX IF NOT EXISTS agent_traces_tenant_idx       ON agent_traces        (tenant_id);
CREATE INDEX IF NOT EXISTS security_events_tenant_idx    ON security_events    (tenant_id);
CREATE INDEX IF NOT EXISTS feedback_ratings_tenant_idx   ON feedback_ratings   (tenant_id);
"""

TENANTS_RLS_DDL = """
-- Row-Level Security: DB enforces tenant isolation even if app code has a bug.
-- The app sets  SET LOCAL app.current_tenant = '<uuid>'  at request start.

ALTER TABLE users              ENABLE ROW LEVEL SECURITY;
ALTER TABLE conversation_turns ENABLE ROW LEVEL SECURITY;
ALTER TABLE approval_requests  ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_traces        ENABLE ROW LEVEL SECURITY;
ALTER TABLE security_events    ENABLE ROW LEVEL SECURITY;
ALTER TABLE feedback_ratings   ENABLE ROW LEVEL SECURITY;

-- Policy: only rows matching the session's tenant_id are visible / writable.
-- USING = filter on SELECT; WITH CHECK = filter on INSERT/UPDATE.
-- Superuser sessions bypass RLS (used by migrations and admin jobs).

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE tablename = 'users' AND policyname = 'tenant_isolation'
  ) THEN
    CREATE POLICY tenant_isolation ON users
        USING      (tenant_id = current_setting('app.current_tenant', TRUE)::UUID)
        WITH CHECK (tenant_id = current_setting('app.current_tenant', TRUE)::UUID);
  END IF;
END $$;

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE tablename = 'conversation_turns' AND policyname = 'tenant_isolation'
  ) THEN
    CREATE POLICY tenant_isolation ON conversation_turns
        USING      (tenant_id = current_setting('app.current_tenant', TRUE)::UUID)
        WITH CHECK (tenant_id = current_setting('app.current_tenant', TRUE)::UUID);
  END IF;
END $$;

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE tablename = 'approval_requests' AND policyname = 'tenant_isolation'
  ) THEN
    CREATE POLICY tenant_isolation ON approval_requests
        USING      (tenant_id = current_setting('app.current_tenant', TRUE)::UUID)
        WITH CHECK (tenant_id = current_setting('app.current_tenant', TRUE)::UUID);
  END IF;
END $$;

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE tablename = 'agent_traces' AND policyname = 'tenant_isolation'
  ) THEN
    CREATE POLICY tenant_isolation ON agent_traces
        USING      (tenant_id = current_setting('app.current_tenant', TRUE)::UUID)
        WITH CHECK (tenant_id = current_setting('app.current_tenant', TRUE)::UUID);
  END IF;
END $$;

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE tablename = 'security_events' AND policyname = 'tenant_isolation'
  ) THEN
    CREATE POLICY tenant_isolation ON security_events
        USING      (tenant_id = current_setting('app.current_tenant', TRUE)::UUID)
        WITH CHECK (tenant_id = current_setting('app.current_tenant', TRUE)::UUID);
  END IF;
END $$;

DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE tablename = 'feedback_ratings' AND policyname = 'tenant_isolation'
  ) THEN
    CREATE POLICY tenant_isolation ON feedback_ratings
        USING      (tenant_id = current_setting('app.current_tenant', TRUE)::UUID)
        WITH CHECK (tenant_id = current_setting('app.current_tenant', TRUE)::UUID);
  END IF;
END $$;
"""

CONVERSATION_TURNS_DDL = """
CREATE TABLE IF NOT EXISTS conversation_turns (
    id           BIGSERIAL PRIMARY KEY,
    session_id   TEXT NOT NULL,
    role         TEXT NOT NULL CHECK (role IN ('user', 'agent')),
    message      TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""
CONVERSATION_TURNS_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS conversation_turns_session_idx
    ON conversation_turns (session_id, id);
"""
USERS_DDL = """
CREATE TABLE IF NOT EXISTS users (
    username       TEXT PRIMARY KEY,
    password_hash  TEXT NOT NULL,
    scopes         TEXT[] NOT NULL DEFAULT '{}',
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""
APPROVAL_REQUESTS_DDL = """
CREATE TABLE IF NOT EXISTS approval_requests (
    id               TEXT PRIMARY KEY,
    action           TEXT NOT NULL,
    params           JSONB NOT NULL DEFAULT '{}',
    reason           TEXT NOT NULL DEFAULT '',
    requested_by     TEXT NOT NULL,
    requested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    status           TEXT NOT NULL DEFAULT 'pending'
                         CHECK (status IN ('pending','approved','rejected','executed','cancelled')),
    decided_by       TEXT,
    decided_at       TIMESTAMPTZ,
    decision_reason  TEXT,
    executed_at      TIMESTAMPTZ,
    execution_result TEXT
);
"""
APPROVAL_REQUESTS_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS approval_requests_status_idx
    ON approval_requests (status, requested_at DESC);
"""
PROMPT_CONFIGS_DDL = """
CREATE TABLE IF NOT EXISTS prompt_configs (
    key        TEXT PRIMARY KEY,
    content    TEXT NOT NULL,
    version    INT  NOT NULL DEFAULT 1,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS prompt_config_history (
    id         BIGSERIAL PRIMARY KEY,
    key        TEXT NOT NULL,
    content    TEXT NOT NULL,
    version    INT  NOT NULL,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TIMESTAMPTZ NOT NULL,
    archived_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS prompt_config_history_key_idx
    ON prompt_config_history (key, version DESC);
"""
FEEDBACK_RATINGS_DDL = """
CREATE TABLE IF NOT EXISTS feedback_ratings (
    id          BIGSERIAL PRIMARY KEY,
    trace_id    TEXT NOT NULL,
    session_id  TEXT,
    username    TEXT NOT NULL DEFAULT 'anonymous',
    rating      SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
    comment     TEXT,
    route       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS feedback_ratings_trace_idx
    ON feedback_ratings (trace_id);
CREATE INDEX IF NOT EXISTS feedback_ratings_created_idx
    ON feedback_ratings (created_at DESC);
"""
SECURITY_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS security_events (
    id           BIGSERIAL PRIMARY KEY,
    occurred_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    username     TEXT NOT NULL DEFAULT 'anonymous',
    session_id   TEXT,
    message_hash TEXT NOT NULL,
    category     TEXT NOT NULL,
    layer        TEXT NOT NULL,
    confidence   FLOAT,
    blocked      BOOLEAN NOT NULL,
    flagged      BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS security_events_username_idx
    ON security_events (username, occurred_at DESC);
"""
BLOCKED_PATTERNS_DDL = """
CREATE TABLE IF NOT EXISTS blocked_patterns (
    id         BIGSERIAL PRIMARY KEY,
    pattern    TEXT NOT NULL,
    category   TEXT NOT NULL,
    is_regex   BOOLEAN NOT NULL DEFAULT FALSE,
    is_active  BOOLEAN NOT NULL DEFAULT TRUE,
    created_by TEXT NOT NULL DEFAULT 'system',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def build_async_engine(async_database_url: str) -> AsyncEngine:
    return create_async_engine(
        async_database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


def build_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def initialize_schema(engine: AsyncEngine) -> None:
    use_alembic = os.getenv("USE_ALEMBIC", "false").lower() in ("1", "true", "yes")
    if use_alembic:
        await _run_alembic_upgrade(engine)
    else:
        await _run_inline_ddl(engine)


async def _run_inline_ddl(engine: AsyncEngine) -> None:
    logger.info("Schema bootstrap: inline DDL mode")
    async with engine.begin() as conn:
        # Tenants must be created first — other tables reference it
        await conn.execute(text(TENANTS_DDL))
        await conn.execute(text(CONVERSATION_TURNS_DDL))
        await conn.execute(text(CONVERSATION_TURNS_INDEX_DDL))
        await conn.execute(text(USERS_DDL))
        await conn.execute(text(APPROVAL_REQUESTS_DDL))
        await conn.execute(text(APPROVAL_REQUESTS_INDEX_DDL))
        await conn.execute(text(PROMPT_CONFIGS_DDL))
        await conn.execute(text(FEEDBACK_RATINGS_DDL))
        await conn.execute(text(SECURITY_EVENTS_DDL))
        await conn.execute(text(BLOCKED_PATTERNS_DDL))
        # Add tenant_id to existing tables + enable RLS
        for stmt in TENANTS_MIGRATE_DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                await conn.execute(text(stmt))
        await conn.execute(text(TENANTS_RLS_DDL))
    logger.info("Schema bootstrap: inline DDL complete")


async def _run_alembic_upgrade(engine: AsyncEngine) -> None:
    import asyncio
    import subprocess
    import sys
    from pathlib import Path

    logger.info("Schema bootstrap: running alembic upgrade head")

    async_url = engine.url.render_as_string(hide_password=False)
    sync_url = (
        async_url
        .replace("postgresql+asyncpg://", "postgresql+psycopg2://")
        .replace("postgres+asyncpg://",   "postgresql+psycopg2://")
    )
    ini_path = Path(__file__).resolve().parents[2] / "alembic.ini"
    env = {**os.environ, "DATABASE_URL": sync_url}

    # Invoke the installed `alembic` console script directly (next to the
    # venv's python interpreter) rather than `-m alembic` (alembic ships no
    # __main__.py) or an in-process import (the repo's own migrations
    # directory is named `alembic/`, which shadows the real package when
    # imported from a process whose cwd is the project root).
    alembic_bin = Path(sys.executable).parent / "alembic"

    def _upgrade():
        return subprocess.run(
            [str(alembic_bin), "-c", str(ini_path), "upgrade", "head"],
            cwd=str(ini_path.parent),
            env=env,
            capture_output=True,
            text=True,
        )

    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, _upgrade)

    if result.returncode != 0:
        logger.error("alembic upgrade failed:\n%s\n%s", result.stdout, result.stderr)
        raise RuntimeError(f"alembic upgrade head failed (rc={result.returncode})")

    logger.info("Schema bootstrap: alembic upgrade complete\n%s", result.stdout.strip())
