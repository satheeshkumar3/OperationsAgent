from __future__ import annotations

from typing import Optional

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import UserRecord
from app.services.tenant.models import DEFAULT_TENANT_ID


class PostgresUserStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get_by_username(
        self,
        username:  str,
        tenant_id: str = DEFAULT_TENANT_ID,
    ) -> Optional[UserRecord]:
        async with self._session_factory() as session:
            result = await session.execute(
                text(
                    "SELECT username, password_hash, scopes, is_active, tenant_id "
                    "FROM users WHERE username = :username AND tenant_id = :tenant_id"
                ),
                {"username": username, "tenant_id": tenant_id},
            )
            row = result.first()
        if row is None:
            return None
        return UserRecord(
            username=row.username,
            password_hash=row.password_hash,
            scopes=list(row.scopes or []),
            is_active=bool(row.is_active),
            tenant_id=str(row.tenant_id),
        )

    async def create(self, user: UserRecord) -> UserRecord:
        try:
            async with self._session_factory() as session:
                await session.execute(
                    text(
                        "INSERT INTO users (username, password_hash, scopes, is_active, tenant_id) "
                        "VALUES (:username, :password_hash, :scopes, :is_active, :tenant_id)"
                    ),
                    {
                        "username":      user.username,
                        "password_hash": user.password_hash,
                        "scopes":        user.scopes,
                        "is_active":     user.is_active,
                        "tenant_id":     user.tenant_id,
                    },
                )
                await session.commit()
        except IntegrityError as exc:
            raise ValueError(f"username already exists: {user.username}") from exc
        return user

    async def upsert_sso_user(
        self,
        username:  str,
        scopes:    list[str],
        tenant_id: str = DEFAULT_TENANT_ID,
    ) -> UserRecord:
        async with self._session_factory() as session:
            await session.execute(
                text(
                    "INSERT INTO users (username, password_hash, scopes, is_active, tenant_id) "
                    "VALUES (:username, '', :scopes, true, :tenant_id) "
                    "ON CONFLICT (username) DO UPDATE SET "
                    "  scopes    = EXCLUDED.scopes, "
                    "  is_active = true"
                ),
                {"username": username, "scopes": scopes, "tenant_id": tenant_id},
            )
            await session.commit()
        return UserRecord(username=username, password_hash="", scopes=scopes,
                          is_active=True, tenant_id=tenant_id)

    async def upsert_admin(self, user: UserRecord) -> None:
        async with self._session_factory() as session:
            await session.execute(
                text(
                    "INSERT INTO users (username, password_hash, scopes, is_active, tenant_id) "
                    "VALUES (:username, :password_hash, :scopes, :is_active, :tenant_id) "
                    "ON CONFLICT (username) DO UPDATE SET "
                    "  password_hash = EXCLUDED.password_hash, "
                    "  scopes        = EXCLUDED.scopes, "
                    "  is_active     = EXCLUDED.is_active"
                ),
                {
                    "username":      user.username,
                    "password_hash": user.password_hash,
                    "scopes":        user.scopes,
                    "is_active":     user.is_active,
                    "tenant_id":     user.tenant_id,
                },
            )
            await session.commit()
