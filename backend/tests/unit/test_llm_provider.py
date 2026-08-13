"""LLM provider contract, demo parsing, OpenAI failure modes, retry."""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import Settings
from app.core.exceptions import ProviderUnavailableError, RateLimitedError
from app.domain.llm_preferences import LLMRawExtraction
from app.providers.llm.demo import DemoLLMProvider, parse_demo_preferences
from app.providers.llm.factory import create_llm_provider, reset_llm_provider_cache
from app.providers.llm.openai_provider import OpenAIProvider
from app.services.preference_extraction_service import PreferenceExtractionService


@pytest.mark.asyncio
async def test_demo_provider_known_example() -> None:
    text = (
        "I am travelling with my parents. I don't want too much walking and "
        "avoid outdoor activities from 12 to 4. I love history and beaches."
    )
    provider = DemoLLMProvider()
    raw = await provider.extract_preferences(
        user_text=text,
        messages=[],
        json_schema={},
    )
    assert provider.is_demo
    assert raw.payload["walking_tolerance"] == "LOW"
    assert "HISTORY" in raw.payload["interests"]
    assert "BEACH" in raw.payload["interests"]
    assert raw.payload["avoid_outdoor"][0]["start"] == "12:00"
    assert raw.payload["avoid_outdoor"][0]["end"] == "16:00"


def test_demo_history_beaches() -> None:
    payload = parse_demo_preferences("I love history and beaches.")
    assert "HISTORY" in payload["interests"]
    assert "BEACH" in payload["interests"]
    assert "Marina Beach" not in json.dumps(payload)


def test_demo_low_walking() -> None:
    payload = parse_demo_preferences("Don't want too much walking.")
    assert payload["walking_tolerance"] == "LOW"


def test_demo_outdoor_noon_to_4() -> None:
    payload = parse_demo_preferences("Avoid outdoor activities from noon to 4.")
    assert payload["avoid_outdoor"][0] == {"start": "12:00", "end": "16:00"}


def test_demo_budget_amount() -> None:
    payload = parse_demo_preferences("I have a budget of ₹5000.")
    assert payload["max_budget"] == 5000.0


def test_demo_no_hallucinated_place() -> None:
    payload = parse_demo_preferences("I like beaches.")
    blob = json.dumps(payload)
    assert "place" not in blob.lower() or "place" not in payload
    assert "Marina" not in blob
    assert payload["max_budget"] is None


def test_factory_demo_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("LLM_ENABLED", "true")
    reset_llm_provider_cache()
    provider = create_llm_provider(Settings(_env_file=None))
    assert provider.is_demo
    assert provider.name == "demo"


def test_factory_real_without_key_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    reset_llm_provider_cache()
    provider = create_llm_provider(Settings(_env_file=None))
    assert not provider.is_demo
    assert provider.is_available is False


@pytest.mark.asyncio
async def test_openai_missing_key() -> None:
    provider = OpenAIProvider(api_key=None)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="hello",
            messages=[{"role": "user", "content": "hello"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "missing_api_key"


@pytest.mark.asyncio
async def test_openai_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out")

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = OpenAIProvider(api_key="sk-test", http_client=client)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="x",
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "timeout"
    await client.aclose()


@pytest.mark.asyncio
async def test_openai_rate_limit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate"}})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = OpenAIProvider(api_key="sk-test", http_client=client, max_retries=0)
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
async def test_openai_invalid_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = OpenAIProvider(api_key="sk-bad", http_client=client)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="x",
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "invalid_api_key"
    await client.aclose()


@pytest.mark.asyncio
async def test_openai_malformed_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "not-json{"}}
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    provider = OpenAIProvider(api_key="sk-test", http_client=client)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.extract_preferences(
            user_text="x",
            messages=[{"role": "user", "content": "x"}],
            json_schema={"type": "object"},
        )
    assert exc.value.details.get("failure_type") == "malformed_json"
    await client.aclose()


class _FlakyLLM:
    name = "mock"
    model = "mock-1"
    is_demo = False
    is_available = True

    def __init__(self) -> None:
        self.calls = 0

    async def extract_preferences(self, **kwargs: object) -> LLMRawExtraction:
        self.calls += 1
        if self.calls == 1:
            return LLMRawExtraction(
                payload={"walking_tolerance": "EXTREME", "interests": []},
                provider=self.name,
                model=self.model,
                latency_ms=1,
            )
        return LLMRawExtraction(
            payload={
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
            },
            provider=self.name,
            model=self.model,
            latency_ms=2,
        )


@pytest.mark.asyncio
async def test_retry_on_invalid_enum() -> None:
    llm = _FlakyLLM()
    service = PreferenceExtractionService(
        llm=llm,
        settings=Settings(
            _env_file=None, llm_enabled=True, llm_max_retries=1, demo_mode=True
        ),
    )
    result = await service.extract("I love history")
    assert result.metadata.retry_count >= 1
    assert result.metadata.validation_success is True
    assert result.preferences is not None
    assert result.preferences.walking_tolerance.value == "LOW"
    assert llm.calls == 2


@pytest.mark.asyncio
async def test_fallback_when_llm_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_ENABLED", "false")
    settings = Settings(_env_file=None)
    assert settings.llm_enabled is False
    service = PreferenceExtractionService(llm=DemoLLMProvider(), settings=settings)
    result = await service.extract("I love beaches")
    assert result.metadata.llm_available is False
    assert result.preferences is None
