"""Google Gemini generateContent adapter with JSON Schema structured output.

Uses httpx only — no SDK. Never logs API keys or full user prompts.
Mirrors OpenAIProvider error mapping and LLMRawExtraction contract.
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

_GENERATE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


def _to_gemini_schema(node: object) -> object:
    """Adapt OpenAI-style JSON Schema to Gemini responseSchema constraints.

    Gemini rejects ``additionalProperties``, ``type: [T, "null"]`` unions, and
    ``null`` enum members. Convert those to nullable fields instead.
    """
    if isinstance(node, list):
        return [_to_gemini_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}
    raw_type = node.get("type")
    nullable = False
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        nullable = "null" in raw_type
        if non_null:
            out["type"] = str(non_null[0]).upper()
        else:
            out["type"] = "STRING"
            nullable = True
    elif isinstance(raw_type, str):
        out["type"] = raw_type.upper()

    for key, value in node.items():
        if key in {"type", "additionalProperties"}:
            continue
        if key == "enum" and isinstance(value, list):
            out["enum"] = [item for item in value if item is not None]
            continue
        out[key] = _to_gemini_schema(value)

    if nullable:
        out["nullable"] = True
    return out


class GeminiProvider:
    """Production LLMProvider adapter for Google Gemini."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-2.0-flash",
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
        return "gemini"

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
            log_event="llm_explanation_complete",
            max_tokens=max(self._max_tokens, 1200),
        )

    async def _structured_completion(
        self,
        *,
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
        log_event: str,
        max_tokens: int,
    ) -> LLMRawExtraction:
        self._ensure_ready()
        started = time.perf_counter()
        body = self._build_request_body(
            messages=messages,
            json_schema=json_schema,
            max_tokens=max_tokens,
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key or "",
        }
        url = _GENERATE_URL.format(model=self._model)

        async def send() -> httpx.Response:
            owns_client = self._http_client is None
            client = self._http_client or httpx.AsyncClient(
                timeout=self._timeout_seconds
            )
            try:
                return await client.post(url, headers=headers, json=body)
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
        if response.status_code in {401, 403}:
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
            payload = self._parse_payload(data)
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

    def _build_request_body(
        self,
        *,
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
        max_tokens: int,
    ) -> dict[str, Any]:
        system_chunks: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            text = message.get("content", "")
            if role == "system":
                system_chunks.append(text)
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
                "responseSchema": _to_gemini_schema(json_schema),
            },
        }
        if system_chunks:
            body["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_chunks)}]
            }
        return body

    @staticmethod
    def _parse_payload(data: dict[str, Any]) -> dict[str, Any]:
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("Gemini response missing candidates")
        parts = candidates[0]["content"]["parts"]
        text_chunks: list[str] = []
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text_chunks.append(part["text"])
        content = "".join(text_chunks)
        payload = json.loads(content)
        if not isinstance(payload, dict):
            raise ValueError("LLM content is not a JSON object")
        return payload

    def _ensure_ready(self) -> None:
        if not self._api_key:
            raise ProviderUnavailableError(
                "LLM API key is not configured.",
                details={"provider": self.name, "failure_type": "missing_api_key"},
            )
