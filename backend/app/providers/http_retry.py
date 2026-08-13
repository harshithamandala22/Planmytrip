"""Bounded HTTP retries for transient provider failures.

Retries only timeouts, network errors, 429, and 5xx.
Never retries 401/403/400 or other client errors.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class _RetryableHttpStatus(Exception):
    """Internal signal to retry a transient HTTP status."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        super().__init__(f"retryable status {response.status_code}")


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(
        exc, (httpx.TimeoutException, httpx.TransportError, _RetryableHttpStatus)
    )


async def request_with_retries(
    send: Callable[[], Awaitable[httpx.Response]],
    *,
    max_attempts: int = 2,
) -> httpx.Response:
    """Execute ``send`` with bounded retries for transient failures.

    ``max_attempts`` includes the first try (1 = no retry).
    After retries are exhausted, the last retryable response is returned so
    callers can map it to a domain error (RateLimitedError / ProviderUnavailable).
    Honors Retry-After (seconds) on 429 when present and small (≤ 2s).
    """
    attempts = max(1, max_attempts)
    last_retryable: httpx.Response | None = None

    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(initial=0.05, max=1.0),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                response = await send()
                if response.status_code in _RETRYABLE_STATUS:
                    last_retryable = response
                    retry_after = response.headers.get("Retry-After")
                    if retry_after is not None:
                        try:
                            delay = float(retry_after)
                        except ValueError:
                            delay = 0.0
                        if 0 < delay <= 2.0:
                            await asyncio.sleep(delay)
                    raise _RetryableHttpStatus(response)
                return response
    except _RetryableHttpStatus as exc:
        return exc.response
    except (httpx.TimeoutException, httpx.TransportError):
        raise

    if last_retryable is not None:  # pragma: no cover
        return last_retryable
    raise RuntimeError("request_with_retries exhausted without response")  # pragma: no cover
