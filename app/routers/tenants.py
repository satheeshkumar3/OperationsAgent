from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.models import UserRecord
from app.security.dependencies import require_scopes
from app.security.scopes import ADMIN
from app.services.tenant.models import TenantRecord
from app.services.tenant.store import TenantStore

router = APIRouter(prefix="/api/v1/tenants", tags=["tenants"])


class TenantOut(BaseModel):
    id:               str
    slug:             str
    name:             str
    is_active:        bool
    plan:             str
    llm_model:        str | None
    rate_limit:       int
    java_backend_url: str | None

    @classmethod
    def from_record(cls, r: TenantRecord) -> "TenantOut":
        return cls(
            id=r.id, slug=r.slug, name=r.name,
            is_active=r.is_active, plan=r.plan,
            llm_model=r.llm_model, rate_limit=r.rate_limit,
            java_backend_url=r.java_backend_url,
        )


class TenantCreateRequest(BaseModel):
    slug: str = Field(..., pattern=r"^[a-z0-9-]+$")
    name: str
    plan: str = "standard"


class TenantUpdateRequest(BaseModel):
    name:             str | None = None
    plan:             str | None = None
    is_active:        bool | None = None
    llm_model:        str | None = None
    llm_provider:     str | None = None
    rate_limit:       int | None = None
    java_backend_url: str | None = None


def _store(request: Request) -> TenantStore:
    return request.app.state.tenant_store


@router.get("", response_model=list[TenantOut])
async def list_tenants(
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> list[TenantOut]:
    tenants = await _store(request).list_all()
    return [TenantOut.from_record(t) for t in tenants]


@router.get("/{tenant_id}", response_model=TenantOut)
async def get_tenant(
    tenant_id: str,
    request:   Request,
    _user:     UserRecord = Depends(require_scopes(ADMIN)),
) -> TenantOut:
    tenant = await _store(request).get_by_id(tenant_id)
    if not tenant:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found")
    return TenantOut.from_record(tenant)


@router.post("", response_model=TenantOut, status_code=status.HTTP_201_CREATED)
async def create_tenant(
    body:    TenantCreateRequest,
    request: Request,
    _user:   UserRecord = Depends(require_scopes(ADMIN)),
) -> TenantOut:
    tenant = await _store(request).create(slug=body.slug, name=body.name, plan=body.plan)
    return TenantOut.from_record(tenant)


@router.patch("/{tenant_id}", response_model=TenantOut)
async def update_tenant(
    tenant_id: str,
    body:      TenantUpdateRequest,
    request:   Request,
    _user:     UserRecord = Depends(require_scopes(ADMIN)),
) -> TenantOut:
    tenant = await _store(request).update(
        tenant_id,
        name=body.name,
        plan=body.plan,
        is_active=body.is_active,
        llm_model=body.llm_model,
        llm_provider=body.llm_provider,
        rate_limit=body.rate_limit,
        java_backend_url=body.java_backend_url,
    )
    if not tenant:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found")
    return TenantOut.from_record(tenant)
