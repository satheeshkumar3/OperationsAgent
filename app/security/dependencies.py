from __future__ import annotations

from typing import Callable

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer

from app.config import Settings
from app.models import UserRecord
from app.security.scopes import user_has_all_scopes
from app.security.tokens import InvalidTokenError, decode_access_token
from app.services.users.base import UserStore

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login", auto_error=False)


def _resolve(request: Request) -> tuple[UserStore, Settings]:
    store: UserStore = request.app.state.user_store
    settings: Settings = request.app.state.settings
    return store, settings


async def get_current_user(
    request: Request,
    token: str | None = Depends(oauth2_scheme),
) -> UserRecord:
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user_store, settings = _resolve(request)
    try:
        claims = decode_access_token(
            token, secret=settings.jwt_secret, algorithm=settings.jwt_algorithm
        )
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"invalid token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = await user_store.get_by_username(claims.username, tenant_id=claims.tenant_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="user not found or inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Make tenant_id available to downstream services via request.state
    request.state.tenant_id = claims.tenant_id

    # Update the RLS ContextVar with the authoritative tenant from the JWT
    # (overrides the header-based default set by TenantMiddleware)
    try:
        from app.persistence.bundle import set_current_tenant
        set_current_tenant(claims.tenant_id)
    except Exception:
        pass

    return user


def require_scopes(*required: str) -> Callable[[UserRecord], UserRecord]:
    async def _check(user: UserRecord = Depends(get_current_user)) -> UserRecord:
        if not user_has_all_scopes(user.scopes, list(required)):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"missing required scopes: {list(required)}",
            )
        return user
    return _check
