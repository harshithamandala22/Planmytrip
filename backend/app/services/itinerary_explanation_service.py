"""Phase 10: narrate deterministic itineraries without altering them."""

from __future__ import annotations

import time

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.core.exceptions import ProviderUnavailableError
from app.core.logging import get_logger
from app.domain.explanation import (
    ExplanationMetadata,
    ItineraryExplanation,
    ItineraryExplanationContext,
)
from app.llm.explanation_prompts import (
    ITINERARY_EXPLANATION_PROMPT_VERSION,
    build_explanation_messages,
)
from app.llm.explanation_schema import EXPLANATION_JSON_SCHEMA, ItineraryExplanationModel
from app.providers.llm.base import LLMProvider
from app.services.explanation_context_builder import build_explanation_context
from app.services.explanation_fallback import build_deterministic_explanation
from app.services.explanation_grounding import validate_explanation_grounding

logger = get_logger(__name__)


class ItineraryExplanationService:
    def __init__(
        self,
        *,
        llm: LLMProvider,
        settings: Settings | None = None,
    ) -> None:
        self._llm = llm
        self._settings = settings or get_settings()

    async def explain_from_payloads(
        self,
        *,
        weather_aware: dict | None = None,
        schedule: dict | None = None,
        plan: dict | None = None,
        preferences: dict | None = None,
    ) -> ItineraryExplanation:
        context = build_explanation_context(
            weather_aware=weather_aware,
            schedule=schedule,
            plan=plan,
            preferences=preferences,
        )
        return await self.explain(context)

    async def explain(self, context: ItineraryExplanationContext) -> ItineraryExplanation:
        """One trip-level explanation call with schema + grounding validation."""
        if not self._settings.llm_enabled:
            return build_deterministic_explanation(
                context,
                provider=self._llm.name,
                model=self._llm.model,
                llm_available=False,
                failure_type="llm_disabled",
                is_demo=self._llm.is_demo,
            )

        if not self._llm.is_available and not self._llm.is_demo:
            return build_deterministic_explanation(
                context,
                provider=self._llm.name,
                model=self._llm.model,
                llm_available=False,
                failure_type="llm_unavailable",
                is_demo=False,
            )

        max_retries = max(0, int(self._settings.llm_max_retries))
        started = time.perf_counter()
        retry_count = 0
        validation_errors: list[str] = []
        last_failure: str | None = None

        for attempt in range(max_retries + 1):
            corrective = attempt > 0
            messages = build_explanation_messages(
                context.to_llm_json(),
                corrective=corrective,
                validation_errors=validation_errors if corrective else None,
            )
            try:
                raw = await self._llm.generate_explanation(
                    context=context.to_llm_json(),
                    messages=messages,
                    json_schema=EXPLANATION_JSON_SCHEMA,
                )
            except ProviderUnavailableError as exc:
                last_failure = str(exc.details.get("failure_type") or "provider_unavailable")
                logger.warning(
                    "llm_explanation_provider_failure",
                    provider=self._llm.name,
                    failure_type=last_failure,
                )
                break

            try:
                model = ItineraryExplanationModel.model_validate(raw.payload)
                explanation = model.to_domain()
            except ValidationError as exc:
                validation_errors = [
                    f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err.get('msg')}"
                    for err in exc.errors()
                ]
                last_failure = "schema_validation"
                retry_count = attempt + 1 if attempt < max_retries else attempt
                logger.info(
                    "llm_explanation_schema_failed",
                    provider=self._llm.name,
                    retry_count=retry_count,
                    error_count=len(validation_errors),
                )
                if attempt >= max_retries:
                    break
                continue

            grounding_errors = validate_explanation_grounding(explanation, context)
            if grounding_errors:
                validation_errors = grounding_errors
                last_failure = "grounding_validation"
                retry_count = attempt + 1 if attempt < max_retries else attempt
                logger.info(
                    "llm_explanation_grounding_failed",
                    provider=self._llm.name,
                    retry_count=retry_count,
                    error_count=len(grounding_errors),
                )
                if attempt >= max_retries:
                    break
                continue

            total_latency = int((time.perf_counter() - started) * 1000)
            meta = ExplanationMetadata(
                provider=raw.provider,
                model=raw.model,
                prompt_version=ITINERARY_EXPLANATION_PROMPT_VERSION,
                latency_ms=total_latency,
                success=True,
                validation_success=True,
                grounding_success=True,
                retry_count=retry_count,
                llm_available=True,
                used_fallback=False,
                failure_type=None,
                is_demo=raw.is_demo,
                explanation_types=(
                    "TRIP_OVERVIEW",
                    "DAY_SUMMARY",
                    "PLACE_REASON",
                    "SELECTION_REASON",
                    "EXCLUSION_REASON",
                    "WEATHER_REASON",
                    "TRADEOFF",
                    "ALGORITHM",
                ),
            )
            logger.info(
                "llm_explanation_success",
                provider=raw.provider,
                model=raw.model,
                prompt_version=ITINERARY_EXPLANATION_PROMPT_VERSION,
                latency_ms=total_latency,
                retry_count=retry_count,
                is_demo=raw.is_demo,
            )
            return ItineraryExplanation(
                overview=explanation.overview,
                days=explanation.days,
                place_reasons=explanation.place_reasons,
                selection_explanations=explanation.selection_explanations,
                exclusions=explanation.exclusions,
                tradeoffs=explanation.tradeoffs,
                weather_notes=explanation.weather_notes,
                scheduling_notes=explanation.scheduling_notes,
                algorithm_notes=explanation.algorithm_notes,
                metadata=meta,
            )

        # Fallback — trip remains successful; explanation uses templates
        logger.info(
            "llm_explanation_fallback",
            provider=self._llm.name,
            failure_type=last_failure,
            retry_count=retry_count,
        )
        return build_deterministic_explanation(
            context,
            provider=self._llm.name,
            model=self._llm.model,
            retry_count=retry_count,
            llm_available=self._llm.is_available or self._llm.is_demo,
            failure_type=last_failure or "validation_failed",
            is_demo=self._llm.is_demo,
        )
