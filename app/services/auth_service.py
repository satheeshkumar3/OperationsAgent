from __future__ import annotations

from app.config import Settings
from app.models import RegisterRequest, TokenResponse, UserPublic, UserRecord
from app.security.passwords import hash_password, verify_password
from app.security.scopes import default_scopes_for_role
from app.security.tokens import encode_access_token
from app.services.tenant.models import DEFAULT_TENANT_ID, DEFAULT_TENANT_SLUG
from app.services.tenant.store import TenantStore
from app.services.users.base import UserStore


class AuthenticationError(Exception):
    """Raised when credentials don't match a known user, or the user is inactive."""


class RegistrationError(Exception):
    """Raised when registration is rejected (e.g., username already taken)."""


class AuthService:
    def __init__(
        self,
        user_store:    UserStore,
        settings:      Settings,
        tenant_store:  TenantStore | None = None,
    ) -> None:
        self._user_store   = user_store
        self._settings     = settings
        self._tenant_store = tenant_store

    async def register(self, request: RegisterRequest, tenant_id: str = DEFAULT_TENANT_ID) -> UserPublic:
        scopes = default_scopes_for_role(request.role)
        record = UserRecord(
            username=request.username,
            password_hash=hash_password(request.password),
            scopes=scopes,
            is_active=True,
            tenant_id=tenant_id,
        )
        try:
            await self._user_store.create(record)
        except ValueError as exc:
            raise RegistrationError(str(exc)) from exc
        return UserPublic(username=record.username, scopes=record.scopes, is_active=True)

    async def login(
        self,
        username:     str,
        password:     str,
        tenant_slug:  str = DEFAULT_TENANT_SLUG,
    ) -> TokenResponse:
        # Resolve tenant_id from slug
        tenant_id = DEFAULT_TENANT_ID
        if self._tenant_store and tenant_slug != DEFAULT_TENANT_SLUG:
            tenant = await self._tenant_store.get_by_slug(tenant_slug)
            if tenant is None:
                raise AuthenticationError("invalid credentials")
            tenant_id = tenant.id

        user = await self._user_store.get_by_username(username, tenant_id=tenant_id)
        if user is None or not user.is_active or not verify_password(password, user.password_hash):
            raise AuthenticationError("invalid credentials")

        token = encode_access_token(
            username=user.username,
            scopes=user.scopes,
            secret=self._settings.jwt_secret,
            algorithm=self._settings.jwt_algorithm,
            expires_minutes=self._settings.access_token_expires_minutes,
            tenant_id=tenant_id,
        )
        return TokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in_seconds=self._settings.access_token_expires_minutes * 60,
            scopes=user.scopes,
        )

    async def login_or_register_sso(
        self,
        username:  str,
        scopes:    list[str],
        tenant_id: str = DEFAULT_TENANT_ID,
    ) -> TokenResponse:
        """Upsert an SSO-authenticated user and return a signed JWT."""
        user = await self._user_store.upsert_sso_user(username, scopes, tenant_id=tenant_id)
        token = encode_access_token(
            username=user.username,
            scopes=user.scopes,
            secret=self._settings.jwt_secret,
            algorithm=self._settings.jwt_algorithm,
            expires_minutes=self._settings.access_token_expires_minutes,
            tenant_id=tenant_id,
        )
        return TokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in_seconds=self._settings.access_token_expires_minutes * 60,
            scopes=user.scopes,
        )

    async def ensure_bootstrap_admin(self) -> None:
        """Idempotent admin upsert from env — always belongs to default tenant."""
        username = self._settings.bootstrap_admin_username
        password = self._settings.bootstrap_admin_password
        if not username or not password:
            return

        existing = await self._user_store.get_by_username(username, tenant_id=DEFAULT_TENANT_ID)
        if existing is not None:
            return

        admin = UserRecord(
            username=username,
            password_hash=hash_password(password),
            scopes=default_scopes_for_role("admin"),
            is_active=True,
            tenant_id=DEFAULT_TENANT_ID,
        )
        await self._user_store.upsert_admin(admin)
