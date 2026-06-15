from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt

from app.services.tenant.models import DEFAULT_TENANT_ID


class InvalidTokenError(Exception):
    """Raised when a token is missing, expired, or fails signature verification."""


@dataclass(frozen=True)
class TokenClaims:
    username:  str
    scopes:    list[str]
    tenant_id: str = DEFAULT_TENANT_ID


def encode_access_token(
    *,
    username:        str,
    scopes:          list[str],
    secret:          str,
    algorithm:       str,
    expires_minutes: int,
    tenant_id:       str = DEFAULT_TENANT_ID,
) -> str:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub":       username,
        "scopes":    list(scopes),
        "tenant_id": tenant_id,          # ← multi-tenancy claim
        "iat":       int(now.timestamp()),
        "exp":       int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(token: str, *, secret: str, algorithm: str) -> TokenClaims:
    try:
        payload = jwt.decode(token, secret, algorithms=[algorithm])
    except jwt.PyJWTError as exc:
        raise InvalidTokenError(str(exc)) from exc

    sub       = payload.get("sub")
    scopes    = payload.get("scopes", [])
    tenant_id = payload.get("tenant_id", DEFAULT_TENANT_ID)

    if not isinstance(sub, str) or not isinstance(scopes, list):
        raise InvalidTokenError("token payload missing required fields")

    return TokenClaims(
        username=sub,
        scopes=[str(s) for s in scopes],
        tenant_id=str(tenant_id),
    )
