"""Configuration-driven LLMProvider selection."""

from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from app.providers.llm.base import LLMProvider
from app.providers.llm.demo import DemoLLMProvider
from app.providers.llm.gemini_provider import GeminiProvider
from app.providers.llm.openai_provider import OpenAIProvider
from app.providers.selection import resolve_provider_mode

_DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"


def _resolve_gemini_model(configured: str) -> str:
    """Use a Gemini model when LLM_MODEL still points at an OpenAI default."""
    model = (configured or "").strip()
    if not model or model.startswith(("gpt-", "o1", "o3", "chatgpt")):
        return _DEFAULT_GEMINI_MODEL
    return model


def create_llm_provider(settings: Settings | None = None) -> LLMProvider:
    cfg = settings or get_settings()
    if not cfg.llm_enabled:
        return DemoLLMProvider(model="demo-llm-disabled")

    mode = resolve_provider_mode(
        cfg.llm_provider, demo_mode=cfg.demo_mode, live_default="openai"
    )
    if mode in {"demo", "demo_llm"}:
        return DemoLLMProvider(
            model=cfg.llm_model if cfg.llm_model.startswith("demo") else "demo-llm-v1"
        )

    if mode in {"gemini", "google_gemini"}:
        return GeminiProvider(
            api_key=cfg.gemini_api_key,
            model=_resolve_gemini_model(cfg.llm_model),
            timeout_seconds=cfg.llm_timeout_seconds,
            max_tokens=cfg.llm_max_tokens,
            max_retries=cfg.provider_max_retries,
        )

    return OpenAIProvider(
        api_key=cfg.resolved_openai_api_key,
        model=cfg.llm_model,
        timeout_seconds=cfg.llm_timeout_seconds,
        max_tokens=cfg.llm_max_tokens,
        max_retries=cfg.provider_max_retries,
    )


@lru_cache
def get_llm_provider() -> LLMProvider:
    return create_llm_provider()


def reset_llm_provider_cache() -> None:
    get_llm_provider.cache_clear()
