from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.services.tenant.models import TenantRecord

logger = logging.getLogger(__name__)


class TenantStore:
    """Postgres-backed tenant CRUD store."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def get_by_id(self, tenant_id: str) -> TenantRecord | None:
        async with self._engine.connect() as conn:
            row = (await conn.execute(
                text("SELECT * FROM tenants WHERE id = :id"),
                {"id": tenant_id},
            )).fetchone()
        return self._row_to_record(row) if row else None

    async def get_by_slug(self, slug: str) -> TenantRecord | None:
        async with self._engine.connect() as conn:
            row = (await conn.execute(
                text("SELECT * FROM tenants WHERE slug = :slug AND is_active = TRUE"),
                {"slug": slug},
            )).fetchone()
        return self._row_to_record(row) if row else None

    async def list_all(self) -> list[TenantRecord]:
        async with self._engine.connect() as conn:
            rows = (await conn.execute(
                text("SELECT * FROM tenants ORDER BY created_at DESC")
            )).fetchall()
        return [self._row_to_record(r) for r in rows]

    async def create(
        self,
        slug:     str,
        name:     str,
        plan:     str = "standard",
    ) -> TenantRecord:
        async with self._engine.begin() as conn:
            row = (await conn.execute(
                text("""
                    INSERT INTO tenants (slug, name, plan)
                    VALUES (:slug, :name, :plan)
                    RETURNING *
                """),
                {"slug": slug, "name": name, "plan": plan},
            )).fetchone()
        logger.info("Tenant created: slug=%s id=%s", slug, row.id)
        return self._row_to_record(row)

    async def update(
        self,
        tenant_id: str,
        *,
        name:             str | None = None,
        plan:             str | None = None,
        is_active:        bool | None = None,
        llm_model:        str | None = None,
        llm_provider:     str | None = None,
        rate_limit:       int | None = None,
        java_backend_url: str | None = None,
    ) -> TenantRecord | None:
        sets = []
        params: dict = {"id": tenant_id, "updated_at": datetime.now(tz=timezone.utc)}
        if name             is not None: sets.append("name = :name");                        params["name"] = name
        if plan             is not None: sets.append("plan = :plan");                        params["plan"] = plan
        if is_active        is not None: sets.append("is_active = :is_active");              params["is_active"] = is_active
        if llm_model        is not None: sets.append("llm_model = :llm_model");              params["llm_model"] = llm_model
        if llm_provider     is not None: sets.append("llm_provider = :llm_provider");        params["llm_provider"] = llm_provider
        if rate_limit       is not None: sets.append("rate_limit = :rate_limit");            params["rate_limit"] = rate_limit
        if java_backend_url is not None: sets.append("java_backend_url = :java_backend_url");params["java_backend_url"] = java_backend_url
        if not sets:
            return await self.get_by_id(tenant_id)

        sets.append("updated_at = :updated_at")
        async with self._engine.begin() as conn:
            row = (await conn.execute(
                text(f"UPDATE tenants SET {', '.join(sets)} WHERE id = :id RETURNING *"),
                params,
            )).fetchone()
        return self._row_to_record(row) if row else None

    @staticmethod
    def _row_to_record(row) -> TenantRecord:
        return TenantRecord(
            id=str(row.id),
            slug=row.slug,
            name=row.name,
            is_active=row.is_active,
            plan=row.plan,
            llm_model=row.llm_model,
            llm_provider=row.llm_provider,
            rate_limit=row.rate_limit,
            java_backend_url=row.java_backend_url,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )
