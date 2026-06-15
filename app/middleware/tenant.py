from __future__ import annotations

import logging

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from app.services.tenant.models import DEFAULT_TENANT_ID

logger = logging.getLogger(__name__)


class TenantMiddleware(BaseHTTPMiddleware):
    """Sets Postgres session variable app.current_tenant for every request.

    Resolution order:
      1. request.state.tenant_id  — set by JWT/API-key dependency after token decode
      2. X-Tenant-Id header       — explicit UUID (service-to-service)
      3. DEFAULT_TENANT_ID        — backward compat for single-tenant operation

    The SET LOCAL makes RLS policies effective for the entire request transaction.
    Falls back to DEFAULT_TENANT_ID silently so unauthenticated endpoints
    (health, docs) don't error.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next) -> Response:
        # Resolve tenant_id — JWT dependency may update request.state.tenant_id later
        tenant_id = (
            getattr(request.state, "tenant_id", None)
            or request.headers.get("X-Tenant-Id")
            or DEFAULT_TENANT_ID
        )
        tenant_str = str(tenant_id)
        request.state.tenant_id = tenant_str

        # Propagate to the SQLAlchemy ContextVar so the event listener
        # issues SET LOCAL app.current_tenant before every SQL statement
        try:
            from app.persistence.bundle import set_current_tenant
            set_current_tenant(tenant_str)
        except Exception:
            pass   # bundle not ready during startup health probes

        return await call_next(request)
