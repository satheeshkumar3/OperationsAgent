from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

DEFAULT_TENANT_ID = "00000000-0000-0000-0000-000000000001"
DEFAULT_TENANT_SLUG = "default"


@dataclass
class TenantRecord:
    id:               str
    slug:             str
    name:             str
    is_active:        bool  = True
    plan:             str   = "standard"
    llm_model:        str | None = None
    llm_provider:     str | None = None
    rate_limit:       int   = 30
    java_backend_url: str | None = None
    created_at:       datetime | None = None
    updated_at:       datetime | None = None
