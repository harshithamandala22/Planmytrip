"""Phase 13: bounded HTTP retries for transient provider failures."""

from __future__ import annotations

import httpx
import pytest

from app.providers.http_retry import request_with_retries


@pytest.mark.asyncio
async def test_retries_then_returns_last_429() -> None:
    calls = {"n": 0}

    async def send() -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, headers={"Retry-After": "0"})

    response = await request_with_retries(send, max_attempts=3)
    assert response.status_code == 429
    assert calls["n"] == 3


@pytest.mark.asyncio
async def test_does_not_retry_400() -> None:
    calls = {"n": 0}

    async def send() -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": "bad"})

    response = await request_with_retries(send, max_attempts=3)
    assert response.status_code == 400
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_retries_5xx_then_succeeds() -> None:
    calls = {"n": 0}

    async def send() -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"ok": True})

    response = await request_with_retries(send, max_attempts=3)
    assert response.status_code == 200
    assert calls["n"] == 2
