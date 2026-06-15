from __future__ import annotations

import logging
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

logger = logging.getLogger(__name__)

# ── Redis-backed sliding window (production, multi-worker safe) ───────────────

class RedisRateLimiter:
    """Redis ZSET sliding window rate limiter.

    Works correctly across multiple Gunicorn workers because state lives in Redis.
    Uses a sorted set per key: members=timestamps, scores=timestamps.
    Sliding window = remove members older than (now - window_seconds).
    """

    def __init__(
        self,
        redis_client,
        max_requests: int = 30,
        window_seconds: int = 60,
        prefix: str = "opsagent:rl",
    ) -> None:
        self._redis   = redis_client
        self._max     = max_requests
        self._window  = window_seconds
        self._prefix  = prefix

    async def is_allowed(self, key: str) -> tuple[bool, int]:
        full_key = f"{self._prefix}:{key}"
        now      = time.time()
        cutoff   = now - self._window

        pipe = self._redis.pipeline()
        pipe.zremrangebyscore(full_key, "-inf", cutoff)   # evict expired
        pipe.zadd(full_key, {str(now): now})              # record this request
        pipe.zcard(full_key)                               # count in window
        pipe.expire(full_key, self._window + 5)            # TTL cleanup
        results = await pipe.execute()

        count = results[2]
        if count > self._max:
            # Undo the add — this request is rejected
            await self._redis.zrem(full_key, str(now))
            # Estimate retry-after from oldest entry
            oldest = await self._redis.zrange(full_key, 0, 0, withscores=True)
            retry_after = int(self._window - (now - oldest[0][1])) + 1 if oldest else self._window
            return False, retry_after
        return True, 0

    def check(self, key: str):
        raise NotImplementedError("Use check_async for Redis limiter")

    async def check_async(self, key: str) -> None:
        allowed, retry_after = await self.is_allowed(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Try again in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )


# ── In-memory fallback (single-worker, used when Redis unavailable) ───────────

class _InMemoryRateLimiter:
    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self._max    = max_requests
        self._window = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def is_allowed(self, key: str) -> tuple[bool, int]:
        now    = time.monotonic()
        cutoff = now - self._window
        bucket = self._buckets[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self._max:
            retry_after = int(self._window - (now - bucket[0])) + 1
            return False, retry_after
        bucket.append(now)
        return True, 0


# ── Unified limiter that picks the right backend ──────────────────────────────

class RateLimiter:
    """Single entry point. Uses Redis when available, falls back to in-memory."""

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: int = 60,
    ) -> None:
        self._max    = max_requests
        self._window = window_seconds
        self._redis_limiter: RedisRateLimiter | None = None
        self._local = _InMemoryRateLimiter(max_requests, window_seconds)

    def set_redis(self, redis_client) -> None:
        self._redis_limiter = RedisRateLimiter(
            redis_client, self._max, self._window
        )
        logger.info("RateLimiter: using Redis backend")

    async def check_async(self, key: str) -> None:
        if self._redis_limiter:
            try:
                await self._redis_limiter.check_async(key)
                return
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("RateLimiter Redis error (%s) — falling back to local", exc)
                self._redis_limiter = None  # disable Redis until restart

        # In-memory fallback
        allowed, retry_after = self._local.is_allowed(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Try again in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )


# ── Singleton limiters ────────────────────────────────────────────────────────

_chat_limiter = RateLimiter(max_requests=30, window_seconds=60)
_ip_limiter   = RateLimiter(max_requests=60, window_seconds=60)


def configure_redis(redis_client) -> None:
    """Called at app startup when Redis is available."""
    _chat_limiter.set_redis(redis_client)
    _ip_limiter.set_redis(redis_client)


async def check_chat_rate_limit(request: Request, username: str) -> None:
    key = f"user:{username}" if username != "anonymous" else f"ip:{_get_ip(request)}"
    await _chat_limiter.check_async(key)


async def check_ip_rate_limit(request: Request) -> None:
    await _ip_limiter.check_async(f"ip:{_get_ip(request)}")


def _get_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
