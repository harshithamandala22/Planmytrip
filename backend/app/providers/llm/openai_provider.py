"""OpenAI Chat Completions adapter with JSON-schema structured output.

Uses httpx only — no SDK. Never logs API keys or full user prompts.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from app.core.exceptions import ProviderUnavailableError, RateLimitedError
from app.core.logging import get_logger
from app.domain.llm_preferences import LLMRawExtraction
from app.providers.http_retry import request_with_retries

logger = get_logger(__name__)

_CHAT_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIProvider:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 15.0,
        max_tokens: int = 800,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._http_client = http_client

    @property
    def name(self) -> str:
        return "openai"

    @property
    def model(self) -> str:
        return self._model

    @property
    def is_demo(self) -> bool:
        return False

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    async def extract_preferences(
        self,
        *,
        user_text: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
    ) -> LLMRawExtraction:
        del user_text
        return await self._structured_completion(
            messages=messages,
            json_schema=json_schema,
            schema_name="travel_preferences",
            log_event="llm_extraction_complete",
            max_tokens=self._max_tokens,
        )

    async def generate_explanation(
        self,
        *,
        context: dict[str, object],
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
    ) -> LLMRawExtraction:
        del context
        return await self._structured_completion(
            messages=messages,
            json_schema=json_schema,
            schema_name="itinerary_explanation",
            log_event="llm_explanation_complete",
            max_tokens=max(self._max_tokens, 1200),
        )

    async def _structured_completion(
        self,
        *,
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
        schema_name: str,
        log_event: str,
        max_tokens: int,
    ) -> LLMRawExtraction:
        self._ensure_ready()
        started = time.perf_counter()
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            },
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        async def send() -> httpx.Response:
            owns_client = self._http_client is None
            client = self._http_client or httpx.AsyncClient(timeout=self._timeout_seconds)
            try:
                return await client.post(_CHAT_URL, headers=headers, json=body)
            finally:
                if owns_client:
                    await client.aclose()

        try:
            response = await request_with_retries(
                send, max_attempts=1 + max(0, self._max_retries)
            )
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                "LLM provider timed out.",
                details={"provider": self.name, "failure_type": "timeout"},
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                "LLM provider unavailable.",
                details={"provider": self.name, "failure_type": "network"},
            ) from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if response.status_code == 401:
            raise ProviderUnavailableError(
                "LLM provider authentication failed.",
                details={"provider": self.name, "failure_type": "invalid_api_key"},
            )
        if response.status_code == 429:
            raise RateLimitedError(
                "LLM provider rate limit exceeded. Please retry shortly.",
                details={"provider": self.name, "failure_type": "rate_limit"},
            )
        if response.status_code >= 400:
            logger.warning(
                "llm_provider_http_error",
                provider=self.name,
                status_code=response.status_code,
            )
            raise ProviderUnavailableError(
                "LLM provider request failed.",
                details={
                    "provider": self.name,
                    "failure_type": "http_error",
                    "status_code": response.status_code,
                },
            )

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            payload = json.loads(content)
            if not isinstance(payload, dict):
                raise ValueError("LLM content is not a JSON object")
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError) as exc:
            raise ProviderUnavailableError(
                "LLM returned malformed structured output.",
                details={"provider": self.name, "failure_type": "malformed_json"},
            ) from exc

        logger.info(
            log_event,
            provider=self.name,
            model=self._model,
            latency_ms=latency_ms,
            success=True,
        )
        return LLMRawExtraction(
            payload=payload,
            provider=self.name,
            model=self._model,
            latency_ms=latency_ms,
            is_demo=False,
        )

    def _ensure_ready(self) -> None:
        if not self._api_key:
            raise ProviderUnavailableError(
                "LLM API key is not configured.",
                details={"provider": self.name, "failure_type": "missing_api_key"},
            )
