"""Versioned LLM prompts and structured-output schemas (Phases 9–10)."""

from app.llm.explanation_prompts import (
    ITINERARY_EXPLANATION_PROMPT_VERSION,
    build_explanation_messages,
)
from app.llm.explanation_schema import EXPLANATION_JSON_SCHEMA, ItineraryExplanationModel
from app.llm.prompts import CONSTRAINT_EXTRACTION_PROMPT_VERSION, build_extraction_messages
from app.llm.schema import EXTRACTION_JSON_SCHEMA, LlmPreferencesModel

__all__ = [
    "CONSTRAINT_EXTRACTION_PROMPT_VERSION",
    "ITINERARY_EXPLANATION_PROMPT_VERSION",
    "EXTRACTION_JSON_SCHEMA",
    "EXPLANATION_JSON_SCHEMA",
    "LlmPreferencesModel",
    "ItineraryExplanationModel",
    "build_extraction_messages",
    "build_explanation_messages",
]
