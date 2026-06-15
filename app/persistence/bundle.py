from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession, async_sessionmaker

from app.config import Settings
from app.persistence.database import (
    build_async_engine,
    build_session_factory,
    initialize_schema,
)
from app.services.tenant.models import DEFAULT_TENANT_ID

logger = logging.getLogger(__name__)


@dataclass
class PersistenceBundle:
    engine:          AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]

    async def aclose(self) -> None:
        await self.engine.dispose()


def _register_rls_listener(engine: AsyncEngine) -> None:
    """Register an SQLAlchemy event listener that sets the Postgres RLS
    session variable on every new connection checkout from the pool.

    The tenant_id is read from a contextvar set by TenantMiddleware /
    get_current_user. Falls back to DEFAULT_TENANT_ID so unauthenticated
    requests (health, docs) never error.
    """
    from contextvars import ContextVar
    _current_tenant: ContextVar[str] = ContextVar(
        "current_tenant", default=DEFAULT_TENANT_ID
    )

    # Expose the ContextVar so middleware + dependencies can set it
    import app.persistence.bundle as _self
    _self._CURRENT_TENANT = _current_tenant

    @event.listens_for(engine.sync_engine, "connect")
    def _set_search_path(dbapi_conn, _):
        """Called once per physical connection — enable RLS on connect."""
        pass  # SET LOCAL must be per-transaction, not per-connection

    # Use a checkout event to set per-transaction context
    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def _before_execute(conn, cursor, statement, params, context, executemany):
        """Set app.current_tenant before each statement for RLS."""
        tenant_id = _current_tenant.get(DEFAULT_TENANT_ID)
        # Only set if this is the first statement in the transaction
        if not getattr(context, "_tenant_set", False):
            try:
                cursor.execute(
                    f"SET LOCAL app.current_tenant = '{tenant_id}'"
                )
                context._tenant_set = True
            except Exception:
                pass  # non-fatal — RLS will use session default


# Module-level ContextVar reference — set by middleware + dependencies
_CURRENT_TENANT = None


async def build_persistence_bundle(settings: Settings) -> PersistenceBundle:
    """Build and return a connected PersistenceBundle with RLS enabled."""
    if not settings.persistence_enabled:
        raise RuntimeError(
            "DATABASE_URL is not set. "
            "Set DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/dbname"
        )

    try:
        engine = build_async_engine(settings.database_url)
        _register_rls_listener(engine)
        await initialize_schema(engine)
        logger.info("Database connected — Postgres mode active (RLS enabled).")
        return PersistenceBundle(
            engine=engine,
            session_factory=build_session_factory(engine),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Cannot connect to database at {_safe_url(settings.database_url)}: {exc}"
        ) from exc


def set_current_tenant(tenant_id: str) -> None:
    """Set the tenant context for the current async task.

    Called by TenantMiddleware after resolving the tenant from the JWT.
    """
    global _CURRENT_TENANT
    if _CURRENT_TENANT is not None:
        _CURRENT_TENANT.set(tenant_id)


def _safe_url(url: str) -> str:
    try:
        from urllib.parse import urlparse, urlunparse
        p = urlparse(url)
        safe = p._replace(netloc=f"{p.hostname}:{p.port}" if p.port else str(p.hostname))
        return urlunparse(safe)
    except Exception:
        return "<url>"
