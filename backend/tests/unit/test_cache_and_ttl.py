"""Phase 13: in-process TTL cache + Redis fallback behavior."""

from __future__ import annotations

import time

import pytest

from app.core import cache as cache_mod
from app.core.ttl_cache import TtlCache


def test_ttl_cache_expires() -> None:
    c: TtlCache[str] = TtlCache()
    c.set("k", "v", ttl_seconds=1)
    assert c.get("k") == "v"
    time.sleep(1.05)
    assert c.get("k") is None


def test_ttl_cache_rejects_non_positive_ttl() -> None:
    c: TtlCache[str] = TtlCache()
    c.set("k", "v", ttl_seconds=0)
    assert c.get("k") is None


@pytest.mark.asyncio
async def test_cache_set_get_memory_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cache_mod.clear_memory_cache()

    class BoomRedis:
        async def get(self, _key: str) -> None:
            raise ConnectionError("redis down")

        async def set(self, *_args: object, **_kwargs: object) -> None:
            raise ConnectionError("redis down")

        async def ping(self) -> bool:
            raise ConnectionError("redis down")

    monkeypatch.setattr(cache_mod, "get_redis_client", lambda: BoomRedis())
    await cache_mod.cache_set("routes:demo:x", '{"ok":true}', ttl_seconds=60)
    assert await cache_mod.cache_get("routes:demo:x") == '{"ok":true}'
    assert await cache_mod.check_redis_connection() is False
    cache_mod.clear_memory_cache()


@pytest.mark.asyncio
async def test_cache_disabled_when_ttl_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    cache_mod.clear_memory_cache()

    class BoomRedis:
        async def get(self, _key: str) -> None:
            raise ConnectionError("redis down")

        async def set(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("should not write when ttl<=0")

    monkeypatch.setattr(cache_mod, "get_redis_client", lambda: BoomRedis())
    await cache_mod.cache_set("k", "v", ttl_seconds=0)
    assert await cache_mod.cache_get("k") is None
