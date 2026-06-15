from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# Cache TTL settings
_RETRIEVAL_TTL  = 3600   # 1 hour  — policy answers change rarely
_BASIC_TTL      = 1800   # 30 min  — general chat responses
_TOOL_TTL       = 60     # 1 min   — live data changes frequently; short TTL only
_DEFAULT_TTL    = 1800


def _ttl_for_route(route: str) -> int:
    return {
        "retrieval": _RETRIEVAL_TTL,
        "basic":     _BASIC_TTL,
        "tool":      _TOOL_TTL,
    }.get(route, _DEFAULT_TTL)


def _cache_key(message: str, route: str | None = None, user_scopes: list[str] | None = None) -> str:
    """Deterministic cache key.

    Includes scopes so different permission levels get different cached answers
    (important for document ACL — user A and user B may get different chunks).
    """
    scope_str = ",".join(sorted(user_scopes or []))
    raw = f"{route or ''}::{scope_str}::{message.strip().lower()}"
    return f"opsagent:reply:{hashlib.sha256(raw.encode()).hexdigest()}"


class ResponseCache:
    """Redis-backed response cache with in-memory LRU fallback.

    Caches full agent replies keyed by (message, route, user_scopes).
    TTL varies by route — tool responses expire in 1 min (live data),
    retrieval responses in 1 hour (policy docs rarely change).

    Falls back to in-memory LRU when Redis is unavailable so the agent
    continues working without caching.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        enabled: bool = True,
        max_local_size: int = 256,
    ) -> None:
        self._enabled        = enabled
        self._redis_url      = redis_url
        self._redis          = None
        self._local: dict[str, tuple[Any, float]] = {}  # key → (value, expires_at)
        self._local_max      = max_local_size
        self._redis_ok       = False

    async def initialize(self) -> None:
        """Connect to Redis. Falls back to local cache on failure."""
        if not self._enabled or not self._redis_url:
            logger.info("ResponseCache: Redis not configured — using local LRU fallback")
            return
        try:
            import redis.asyncio as aioredis  # type: ignore[import]
            self._redis = aioredis.from_url(
                self._redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=1,
            )
            await self._redis.ping()
            self._redis_ok = True
            logger.info("ResponseCache: connected to Redis at %s", self._redis_url)
        except Exception as exc:
            logger.warning("ResponseCache: Redis unavailable (%s) — using local LRU", exc)
            self._redis_ok = False

    async def aclose(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()

    async def get(
        self,
        message: str,
        route: str | None = None,
        user_scopes: list[str] | None = None,
    ) -> dict | None:
        """Return cached response dict or None on miss."""
        if not self._enabled:
            return None
        key = _cache_key(message, route, user_scopes)
        try:
            if self._redis_ok and self._redis:
                raw = await self._redis.get(key)
                if raw:
                    logger.debug("ResponseCache HIT (Redis): %s", key[:16])
                    return json.loads(raw)
            else:
                entry = self._local.get(key)
                if entry and entry[1] > time.monotonic():
                    logger.debug("ResponseCache HIT (local): %s", key[:16])
                    return entry[0]
                if entry:
                    del self._local[key]  # expired
        except Exception as exc:
            logger.debug("ResponseCache get failed (%s)", exc)
        return None

    async def set(
        self,
        message: str,
        value: dict,
        route: str | None = None,
        user_scopes: list[str] | None = None,
    ) -> None:
        """Store response in cache with route-appropriate TTL."""
        if not self._enabled:
            return
        key = _cache_key(message, route, user_scopes)
        ttl = _ttl_for_route(route or "")
        try:
            if self._redis_ok and self._redis:
                await self._redis.setex(key, ttl, json.dumps(value, default=str))
                logger.debug("ResponseCache SET (Redis) key=%s ttl=%ds", key[:16], ttl)
            else:
                # Local LRU — evict oldest if full
                if len(self._local) >= self._local_max:
                    oldest = min(self._local, key=lambda k: self._local[k][1])
                    del self._local[oldest]
                self._local[key] = (value, time.monotonic() + ttl)
                logger.debug("ResponseCache SET (local) key=%s ttl=%ds", key[:16], ttl)
        except Exception as exc:
            logger.debug("ResponseCache set failed (%s)", exc)

    async def invalidate_document(self, source: str) -> int:
        """Invalidate all cached responses that may have used a given document.

        Called when a document is updated or deleted. Since we can't know which
        cached answers drew from `source`, we flush the entire retrieval namespace.
        Returns number of keys deleted (Redis only; 0 for local cache).
        """
        if not self._enabled:
            return 0
        try:
            if self._redis_ok and self._redis:
                pattern = "opsagent:reply:*"
                keys = await self._redis.keys(pattern)
                if keys:
                    await self._redis.delete(*keys)
                    logger.info(
                        "ResponseCache: invalidated %d keys after document update (%s)",
                        len(keys), source,
                    )
                return len(keys)
            else:
                n = len(self._local)
                self._local.clear()
                logger.info("ResponseCache: cleared local cache after document update (%s)", source)
                return n
        except Exception as exc:
            logger.warning("ResponseCache invalidation failed (%s)", exc)
            return 0

    @property
    def backend(self) -> str:
        return "redis" if self._redis_ok else "local-lru"
