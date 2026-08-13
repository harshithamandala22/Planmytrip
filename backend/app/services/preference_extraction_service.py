"""LLM preference extraction with validation, retry, and graceful fallback."""

from __future__ import annotations

import time

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.core.exceptions import ProviderUnavailableError
from app.core.logging import get_logger
from app.domain.llm_preferences import (
    HourWindow,
    LLMExtractionMetadata,
    NaturalLanguagePreferences,
)
from app.llm.prompts import (
    CONSTRAINT_EXTRACTION_PROMPT_VERSION,
    build_extraction_messages,
)
from app.llm.schema import EXTRACTION_JSON_SCHEMA, LlmPreferencesModel
from app.providers.llm.base import LLMProvider
from app.services.constraint_translator import TranslatedConstraints, translate_preferences

logger = get_logger(__name__)


class PreferenceExtractionResult:
    def __init__(
        self,
        *,
        preferences: NaturalLanguagePreferences | None,
        translated: TranslatedConstraints | None,
        metadata: LLMExtractionMetadata,
        validation_errors: list[str] | None = None,
    ) -> None:
        self.preferences = preferences
        self.translated = translated
        self.metadata = metadata
        self.validation_errors = validation_errors or []


class PreferenceExtractionService:
    def __init__(
        self,
        *,
        llm: LLMProvider,
        settings: Settings | None = None,
    ) -> None:
        self._llm = llm
        self._settings = settings or get_settings()

    def daypart_windows(self) -> dict[str, HourWindow]:
        return {
            name: HourWindow(start=start, end=end)
            for name, (start, end) in self._settings.daypart_window_map().items()
        }

    async def extract(self, text: str) -> PreferenceExtractionResult:
        """Parse natural language → validated preferences (never an itinerary)."""
        cleaned = (text or "").strip()
        if not cleaned:
            meta = LLMExtractionMetadata(
                provider=self._llm.name,
                model=self._llm.model,
                prompt_version=CONSTRAINT_EXTRACTION_PROMPT_VERSION,
                latency_ms=0,
                success=False,
                validation_success=False,
                retry_count=0,
                llm_available=self._llm.is_available,
                failure_type="empty_input",
                is_demo=self._llm.is_demo,
            )
            return PreferenceExtractionResult(
                preferences=None,
                translated=None,
                metadata=meta,
                validation_errors=["text must not be empty"],
            )

        llm_enabled = bool(getattr(self._settings, "llm_enabled", True))
        if not llm_enabled:
            meta = LLMExtractionMetadata(
                provider=self._llm.name,
                model=self._llm.model,
                prompt_version=CONSTRAINT_EXTRACTION_PROMPT_VERSION,
                latency_ms=0,
                success=False,
                validation_success=False,
                retry_count=0,
                llm_available=False,
                failure_type="llm_unavailable",
                is_demo=self._llm.is_demo,
            )
            logger.info(
                "llm_extraction_unavailable",
                provider=self._llm.name,
                failure_type="llm_disabled",
            )
            return PreferenceExtractionResult(
                preferences=None, translated=None, metadata=meta
            )

        if not self._llm.is_available and not self._llm.is_demo:
            meta = LLMExtractionMetadata(
                provider=self._llm.name,
                model=self._llm.model,
                prompt_version=CONSTRAINT_EXTRACTION_PROMPT_VERSION,
                latency_ms=0,
                success=False,
                validation_success=False,
                retry_count=0,
                llm_available=False,
                failure_type="llm_unavailable",
                is_demo=False,
            )
            logger.info(
                "llm_extraction_unavailable",
                provider=self._llm.name,
                failure_type="llm_unavailable",
            )
            return PreferenceExtractionResult(
                preferences=None, translated=None, metadata=meta
            )

        max_retries = max(0, int(self._settings.llm_max_retries))
        started = time.perf_counter()
        retry_count = 0
        validation_errors: list[str] = []
        last_failure: str | None = None

        for attempt in range(max_retries + 1):
            corrective = attempt > 0
            messages = build_extraction_messages(
                cleaned,
                corrective=corrective,
                validation_errors=validation_errors if corrective else None,
            )
            try:
                raw = await self._llm.extract_preferences(
                    user_text=cleaned,
                    messages=messages,
                    json_schema=EXTRACTION_JSON_SCHEMA,
                )
            except ProviderUnavailableError as exc:
                last_failure = str(exc.details.get("failure_type") or "provider_unavailable")
                logger.warning(
                    "llm_extraction_provider_failure",
                    provider=self._llm.name,
                    failure_type=last_failure,
                    retry_count=retry_count,
                )
                break

            try:
                model = LlmPreferencesModel.model_validate(raw.payload)
                prefs = model.to_domain(daypart_windows=self.daypart_windows())
                translated = translate_preferences(prefs, settings=self._settings)
                total_latency = int((time.perf_counter() - started) * 1000)
                meta = LLMExtractionMetadata(
                    provider=raw.provider,
                    model=raw.model,
                    prompt_version=CONSTRAINT_EXTRACTION_PROMPT_VERSION,
                    latency_ms=total_latency,
                    success=True,
                    validation_success=True,
                    retry_count=retry_count,
                    llm_available=True,
                    failure_type=None,
                    is_demo=raw.is_demo,
                )
                logger.info(
                    "llm_extraction_success",
                    provider=raw.provider,
                    model=raw.model,
                    prompt_version=CONSTRAINT_EXTRACTION_PROMPT_VERSION,
                    latency_ms=total_latency,
                    validation_success=True,
                    retry_count=retry_count,
                    is_demo=raw.is_demo,
                )
                return PreferenceExtractionResult(
                    preferences=prefs,
                    translated=translated,
                    metadata=meta,
                )
            except ValidationError as exc:
                validation_errors = [
                    f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err.get('msg')}"
                    for err in exc.errors()
                ]
                last_failure = "schema_validation"
                retry_count = attempt + 1 if attempt < max_retries else attempt
                logger.info(
                    "llm_extraction_validation_failed",
                    provider=self._llm.name,
                    retry_count=retry_count,
                    error_count=len(validation_errors),
                )
                if attempt >= max_retries:
                    break
                retry_count = attempt + 1
                continue

        total_latency = int((time.perf_counter() - started) * 1000)
        meta = LLMExtractionMetadata(
            provider=self._llm.name,
            model=self._llm.model,
            prompt_version=CONSTRAINT_EXTRACTION_PROMPT_VERSION,
            latency_ms=total_latency,
            success=False,
            validation_success=False,
            retry_count=retry_count,
            llm_available=self._llm.is_available or self._llm.is_demo,
            failure_type=last_failure or "validation_failed",
            is_demo=self._llm.is_demo,
        )
        return PreferenceExtractionResult(
            preferences=None,
            translated=None,
            metadata=meta,
            validation_errors=validation_errors,
        )
