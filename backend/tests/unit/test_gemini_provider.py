"""GeminiProvider contract, failure modes, and factory selection."""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import Settings
from app.core.exceptions import ProviderUnavailableError, RateLimitedError
from app.providers.llm.factory import create_llm_provider, reset_llm_provider_cache
from app.providers.llm.gemini_provider import GeminiProvider, _to_gemini_schema

_PREF_PAYLOAD = {
    "interests": ["HISTORY"],
    "walking_tolerance": "LOW",
    "travel_pace": None,
    "preferred_hours": [],
    "avoided_hours": [],
    "avoid_outdoor": [],
    "preferred_dayparts": [],
    "avoided_dayparts": [],
    "indoor_outdoor_preference": None,
    "max_daily_travel_time_minutes": None,
    "max_daily_distance_km": None,
    "max_attractions": None,
    "max_budget": None,
    "budget_preference": None,
    "objective": None,
    "break_frequency": None,
    "rain_sensitivity": None,
    "heat_sensitivity": None,
}

_EXPL_PAYLOAD = {
    "overview": "A calm history-focused day.",
    "days": [
        {
            "day": 1,
            "date": None,
            "summary": "Morning forts, afternoon museum.",
            "highlights": ["Fort St. George"],
        }
    ],
    "place_reasons": [
        {
            "place_id": "p1",
            "place_name": "Fort St. George",
            "reason": "Matches history interest.",
            "bullets": ["Must visit"],
        }
    ],
    "selection_explanations": [],
    "exclusions": [],
    "tradeoffs": [],
    "weather_notes": [],
    "scheduling_notes": [],
    "algorithm_notes": [],
}


def _gemini_ok(payload: dict) -> dict:
    return {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": json.dumps(payload)}],
                    "role": "model",
                }
            }
        ]
    }


def test_to_gemini_schema_strips_additional_properties_and_null_unions() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "walking_tolerance": {
                "type": ["string", "null"],
                "enum": ["LOW", "MEDIUM", None],
            },
            "interests": {"type": "array", "items": {"type": "string"}},
        },
    }
    converted = _to_gemini_schema(schema)
    assert isinstance(converted, dict)
    assert "additionalProperties" not in converted
    props = converted["properties"]
    assert isinstance(props, dict)
    walking = props["walking_tolerance"]
    assert isinstance(walking, dict)
    assert walking["type"] == "STRING"
    assert walking["nullable"] is True
    assert walking["enum"] == ["LOW", "MEDIUM"]
    interests = props["interests"]
    assert isinstance(interests, dict)
    assert interests["type"] == "ARRAY"


def test_factory_selects_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    reset_llm_provider_cache()
    provider = create_llm_provider(Settings(_env_file=None))
    assert provider.name == "gemini"
    assert provider.is_demo is False
    assert provider.is_available is True
    assert provider.model == "gemini-2.0-flash"


def test_factory_demo_mode_auto_uses_demo_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reset_llm_provider_cache()
    provider = create_llm_provider(Settings(_env_file=None))
    assert provider.name == "demo"
    assert provider.is_demo is True


def test_factory_demo_mode_allows_gemini_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    reset_llm_provider_cache()
    provider = create_llm_provider(Settings(_env_file=None))
    assert provider.name == "gemini"
    assert provider.is_demo is False


def test_factory_openai_still_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reset_llm_provider_cache()
    provider = create_llm_provider(Settings(_env_file=None))
    assert provider.name == "openai"


@pytest.mark.asyncio
async def test_gemini_missing_key() -> None:
    provider = GeminiProvider(api_key=None)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="hello",
            messages=[{"role": "user", "content": "hello"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "missing_api_key"


@pytest.mark.asyncio
async def test_gemini_preference_extraction_success() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        assert "key=" not in str(request.url)
        assert request.headers.get("x-goog-api-key") == "gem-test"
        return httpx.Response(200, json=_gemini_ok(_PREF_PAYLOAD))

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = GeminiProvider(
        api_key="gem-test", model="gemini-2.0-flash", http_client=client
    )
    raw = await provider.extract_preferences(
        user_text="I love history",
        messages=[
            {"role": "system", "content": "Extract preferences only."},
            {"role": "user", "content": "I love history"},
        ],
        json_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {"interests": {"type": "array"}},
        },
    )
    assert raw.provider == "gemini"
    assert raw.is_demo is False
    assert raw.payload["interests"] == ["HISTORY"]
    body = captured["body"]
    assert isinstance(body, dict)
    assert "systemInstruction" in body
    gen = body["generationConfig"]
    assert isinstance(gen, dict)
    assert gen["responseMimeType"] == "application/json"
    assert "additionalProperties" not in gen["responseSchema"]
    await client.aclose()


@pytest.mark.asyncio
async def test_gemini_explanation_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_gemini_ok(_EXPL_PAYLOAD))

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = GeminiProvider(api_key="gem-test", http_client=client)
    raw = await provider.generate_explanation(
        context={"overview_facts": []},
        messages=[{"role": "user", "content": "Explain this itinerary."}],
        json_schema={"type": "object", "properties": {"overview": {"type": "string"}}},
    )
    assert raw.payload["overview"] == "A calm history-focused day."
    assert raw.provider == "gemini"
    await client.aclose()


@pytest.mark.asyncio
async def test_gemini_malformed_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "not-json{"}], "role": "model"}}
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = GeminiProvider(api_key="gem-test", http_client=client)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="x",
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "malformed_json"
    await client.aclose()


@pytest.mark.asyncio
async def test_gemini_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out")

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = GeminiProvider(api_key="gem-test", http_client=client)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="x",
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "timeout"
    await client.aclose()


@pytest.mark.asyncio
async def test_gemini_rate_limit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate"}})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = GeminiProvider(api_key="gem-test", http_client=client, max_retries=0)
    with pytest.raises(RateLimitedError) as exc:
        await provider.extract_preferences(
            user_text="x",
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
        )
    assert exc.value.status_code == 429
    assert exc.value.details.get("failure_type") == "rate_limit"
    await client.aclose()


@pytest.mark.asyncio
async def test_gemini_server_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "busy"}})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = GeminiProvider(api_key="gem-test", http_client=client, max_retries=0)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="x",
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "http_error"
    assert exc.value.details.get("status_code") == 503
    await client.aclose()


@pytest.mark.asyncio
async def test_gemini_invalid_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"message": "API key not valid"}})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = GeminiProvider(api_key="bad-key", http_client=client)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="x",
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "invalid_api_key"
    assert "bad-key" not in str(exc.value.details)
    await client.aclose()
