"""LLMProvider interface — preference extraction + itinerary explanation."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.llm_preferences import LLMRawExtraction


@runtime_checkable
class LLMProvider(Protocol):
    @property
    def name(self) -> str:
        ...

    @property
    def model(self) -> str:
        ...

    @property
    def is_demo(self) -> bool:
        ...

    @property
    def is_available(self) -> bool:
        """False when credentials/config prevent real LLM calls."""
        ...

    async def extract_preferences(
        self,
        *,
        user_text: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
    ) -> LLMRawExtraction:
        """Return structured preferences JSON. Must not plan routes/itineraries."""
        ...

    async def generate_explanation(
        self,
        *,
        context: dict[str, object],
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
    ) -> LLMRawExtraction:
        """Narrate a deterministic itinerary as structured JSON. Must not alter it."""
        ...
