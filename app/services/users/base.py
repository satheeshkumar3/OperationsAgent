from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from app.models import UserRecord


@runtime_checkable
class UserStore(Protocol):
    async def get_by_username(self, username: str) -> Optional[UserRecord]: ...

    async def create(self, user: UserRecord) -> UserRecord:
        """Insert a user. Must raise ValueError if the username is taken."""
        ...

    async def upsert_admin(self, user: UserRecord) -> None:
        """Create-or-replace, used only for the bootstrap admin path."""
        ...

    async def upsert_sso_user(self, username: str, scopes: list[str]) -> UserRecord:
        """Create-or-update a user that authenticated via SSO (no password).

        On conflict, the scopes are refreshed to reflect current IdP group
        membership so permission changes in the IdP take effect on next login.
        """
        ...
