"""Alembic environment configuration.

Supports both:
  - Synchronous migrations (run_migrations_online via psycopg/sync URL)
  - Offline mode (SQL script generation)

The DATABASE_URL env var drives the connection. We derive the synchronous
psycopg URL from it the same way app/config.py does.
"""
from __future__ import annotations

import os
import re
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

# ── Alembic config object ────────────────────────────────────────────────────
config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# No ORM metadata — we use raw DDL migrations, so target_metadata stays None.
target_metadata = None


# ── URL resolution ───────────────────────────────────────────────────────────

def _sync_url(url: str) -> str:
    """Convert an asyncpg URL to a psycopg2/psycopg sync URL for Alembic."""
    url = re.sub(r"^postgresql\+asyncpg://", "postgresql+psycopg2://", url)
    url = re.sub(r"^postgres\+asyncpg://",   "postgresql+psycopg2://", url)
    # Fall back to plain postgresql:// if no driver prefix
    if not url.startswith("postgresql"):
        url = "postgresql+psycopg2://" + url.split("://", 1)[-1]
    return url


def _get_url() -> str:
    raw = os.environ.get("DATABASE_URL", "")
    if not raw:
        raise ValueError(
            "DATABASE_URL is not set. "
            "Export it before running alembic, e.g.:\n"
            "  export DATABASE_URL=postgresql+asyncpg://opsagent:opsagent@localhost:5432/opsagent"
        )
    return _sync_url(raw)


# ── Offline mode ─────────────────────────────────────────────────────────────

def run_migrations_offline() -> None:
    """Generate SQL without a live DB connection."""
    url = _get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


# ── Online mode ──────────────────────────────────────────────────────────────

def run_migrations_online() -> None:
    """Apply migrations against a live DB connection."""
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = _get_url()

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
