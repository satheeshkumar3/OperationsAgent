from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sqlalchemy import text

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)

# ── Default prompts — used when DB has no override for a key ─────────────────
# These are imported from llm_service at runtime to avoid circular imports.
_DEFAULTS: dict[str, str] = {}


class PromptStore:
    """Manages operator-configurable prompts stored in the DB.

    Prompts are loaded from the DB at startup and cached in memory.
    Operators can update them via the admin API without redeployment.
    Falls back to hardcoded defaults when a key is not in the DB.

    Table: prompt_configs (key TEXT PK, content TEXT, version INT, updated_by TEXT, updated_at TIMESTAMPTZ)
    """

    def __init__(self, engine: "AsyncEngine") -> None:
        self._engine  = engine
        self._cache:  dict[str, str] = {}

    async def initialize(self) -> None:
        """Load all custom prompts from DB into cache."""
        try:
            async with self._engine.connect() as conn:
                rows = await conn.execute(
                    text("SELECT key, content FROM prompt_configs")
                )
                for row in rows.fetchall():
                    self._cache[row.key] = row.content
            logger.info(
                "PromptStore loaded %d custom prompt(s) from DB.", len(self._cache)
            )
        except Exception as exc:
            logger.warning("PromptStore initialization failed (%s) — using defaults.", exc)

    def get(self, key: str) -> str:
        """Return DB-overridden prompt or hardcoded default."""
        if key in self._cache:
            return self._cache[key]
        default = _DEFAULTS.get(key, "")
        if not default:
            logger.warning("PromptStore: no prompt found for key %r", key)
        return default

    async def update(
        self,
        key: str,
        content: str,
        updated_by: str = "admin",
    ) -> None:
        """Persist a prompt update, archive the old version, and refresh cache."""
        if key not in _DEFAULTS:
            raise ValueError(
                f"Unknown prompt key {key!r}. Valid keys: {sorted(_DEFAULTS)}"
            )
        async with self._engine.begin() as conn:
            # Archive current version before overwriting
            await conn.execute(
                text("""
                    INSERT INTO prompt_config_history (key, content, version, updated_by, updated_at)
                    SELECT key, content, version, updated_by, updated_at
                    FROM   prompt_configs
                    WHERE  key = :key
                """),
                {"key": key},
            )
            # Upsert new version
            await conn.execute(
                text("""
                    INSERT INTO prompt_configs (key, content, updated_by)
                    VALUES (:key, :content, :updated_by)
                    ON CONFLICT (key) DO UPDATE
                        SET content    = EXCLUDED.content,
                            updated_by = EXCLUDED.updated_by,
                            version    = prompt_configs.version + 1,
                            updated_at = NOW()
                """),
                {"key": key, "content": content, "updated_by": updated_by},
            )
        self._cache[key] = content
        logger.info("PromptStore updated key=%r by=%s", key, updated_by)

    async def rollback(self, key: str, version: int, updated_by: str = "admin") -> str:
        """Restore a specific historical version of a prompt.

        Returns the restored content.
        Raises ValueError if the version does not exist in history.
        """
        async with self._engine.begin() as conn:
            row = await conn.execute(
                text("""
                    SELECT content FROM prompt_config_history
                    WHERE  key = :key AND version = :version
                    ORDER  BY archived_at DESC
                    LIMIT  1
                """),
                {"key": key, "version": version},
            )
            result = row.fetchone()
            if result is None:
                raise ValueError(
                    f"No history found for prompt {key!r} version {version}. "
                    f"Use GET /api/v1/prompts/{key}/history to list available versions."
                )
            old_content = result.content

        await self.update(key, old_content, updated_by=f"{updated_by} (rollback to v{version})")
        logger.info("PromptStore rolled back key=%r to version=%d by=%s", key, version, updated_by)
        return old_content

    async def get_history(self, key: str, limit: int = 20) -> list[dict]:
        """Return version history for a prompt key, newest first."""
        async with self._engine.connect() as conn:
            rows = await conn.execute(
                text("""
                    SELECT version, updated_by, updated_at, archived_at,
                           LEFT(content, 200) AS content_preview
                    FROM   prompt_config_history
                    WHERE  key = :key
                    ORDER  BY version DESC
                    LIMIT  :limit
                """),
                {"key": key, "limit": limit},
            )
            return [
                {
                    "version":         r.version,
                    "updated_by":      r.updated_by,
                    "updated_at":      r.updated_at.isoformat(),
                    "archived_at":     r.archived_at.isoformat(),
                    "content_preview": r.content_preview,
                }
                for r in rows.fetchall()
            ]

    async def reset(self, key: str, updated_by: str = "admin") -> None:
        """Delete DB override and revert to hardcoded default (archives current first)."""
        async with self._engine.begin() as conn:
            # Archive before deleting
            await conn.execute(
                text("""
                    INSERT INTO prompt_config_history (key, content, version, updated_by, updated_at)
                    SELECT key, content, version, updated_by, updated_at
                    FROM   prompt_configs WHERE key = :key
                """),
                {"key": key},
            )
            await conn.execute(
                text("DELETE FROM prompt_configs WHERE key = :key"),
                {"key": key},
            )
        self._cache.pop(key, None)
        logger.info("PromptStore reset key=%r to default by=%s", key, updated_by)

    async def list_all(self) -> list[dict]:
        """Return all prompts (DB overrides + defaults for missing keys)."""
        result = []
        for key, default in sorted(_DEFAULTS.items()):
            overridden = key in self._cache
            result.append({
                "key":        key,
                "content":    self._cache.get(key, default),
                "is_default": not overridden,
                "default":    default,
            })
        return result


def register_defaults(defaults: dict[str, str]) -> None:
    """Called once at startup by llm_service to register hardcoded prompt defaults."""
    _DEFAULTS.update(defaults)
