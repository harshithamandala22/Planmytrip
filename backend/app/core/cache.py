"""Redis client access, connectivity check, and typed cache helpers.

Kept generic so provider adapters can cache place searches, route matrices,
and weather lookups without duplicating connection setup. Secrets must never
be written into cache keys or values.
"""

from __future__ import annotations

from functools import lru_cache

import redis.asyncio as redis

from app.config import get_settings
from app.core.ttl_cache import TtlCache

_memory_cache: TtlCache[str] = TtlCache()


@lru_cache
def get_redis_client() -> redis.Redis:
    settings = get_settings()
    return redis.from_url(settings.redis_url, decode_responses=True)


async def check_redis_connection() -> bool:
    """Lightweight connectivity check used by the health endpoint."""
    try:
        client = get_redis_client()
        return bool(await client.ping())
    except Exception:
        return False


async def cache_get(key: str) -> str | None:
    """Read a string cache entry. Tries Redis, then in-process TTL cache."""
    try:
        client = get_redis_client()
        value = await client.get(key)
        if isinstance(value, str):
            return value
    except Exception:
        pass
    return _memory_cache.get(key)


async def cache_set(key: str, value: str, *, ttl_seconds: int) -> None:
    """Write a string cache entry with TTL to Redis and/or memory fallback."""
    if ttl_seconds <= 0:
        return
    try:
        client = get_redis_client()
        await client.set(key, value, ex=ttl_seconds)
    except Exception:
        pass
    _memory_cache.set(key, value, ttl_seconds=ttl_seconds)


def clear_memory_cache() -> None:
    """Test helper — clear the in-process fallback cache."""
    _memory_cache.clear()
