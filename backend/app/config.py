"""Centralized application configuration.

All configuration is sourced from environment variables (see `.env.example`).
No secrets or environment-specific values should ever be hardcoded elsewhere
in the codebase -- import `get_settings()` instead.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment / `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "Intelligent Travel Planning & Route Optimization Engine"
    environment: Literal["development", "test", "production"] = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # --- Demo mode ---
    # When true, providers default to deterministic seeded adapters unless a
    # per-provider override is set (PLACE_PROVIDER / ROUTE_PROVIDER /
    # WEATHER_PROVIDER / LLM_PROVIDER). Use "auto" to follow DEMO_MODE.
    demo_mode: bool = Field(default=True, alias="DEMO_MODE")
    place_provider: str = Field(
        default="auto",
        alias="PLACE_PROVIDER",
        description="Place adapter: auto|demo|google",
    )
    route_provider: str = Field(
        default="auto",
        alias="ROUTE_PROVIDER",
        description="Route adapter: auto|demo|google",
    )

    # --- Database ---
    database_url: str = Field(
        default="postgresql+asyncpg://travel:travel@localhost:5432/travel_planner",
        alias="DATABASE_URL",
    )
    database_echo: bool = False

    # --- Cache ---
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    cache_default_ttl_seconds: int = Field(default=3600, ge=0)
    route_cache_ttl_seconds: int = Field(
        default=3600,
        ge=0,
        alias="ROUTE_CACHE_TTL_SECONDS",
        description="TTL for cached Google Routes / route-matrix responses.",
    )

    # --- CORS ---
    cors_allow_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://localhost:3000"]
    )

    # --- External provider credentials (never used directly outside providers/) ---
    google_places_api_key: str | None = Field(default=None, alias="GOOGLE_PLACES_API_KEY")
    google_routes_api_key: str | None = Field(default=None, alias="GOOGLE_ROUTES_API_KEY")
    # Optional alias accepted by Settings; resolved via resolved_google_routes_api_key.
    google_maps_api_key: str | None = Field(default=None, alias="GOOGLE_MAPS_API_KEY")
    weather_api_key: str | None = Field(default=None, alias="WEATHER_API_KEY")
    weather_provider: str = Field(
        default="auto",
        alias="WEATHER_PROVIDER",
        description="Weather adapter: auto|openweather|demo (auto follows DEMO_MODE).",
    )
    weather_cache_ttl_seconds: int = Field(
        default=1800,
        ge=0,
        alias="WEATHER_CACHE_TTL_SECONDS",
        description="TTL for cached weather forecasts.",
    )
    llm_api_key: str | None = Field(default=None, alias="LLM_API_KEY")
    openai_api_key: str | None = Field(
        default=None,
        alias="OPENAI_API_KEY",
        description="Optional alias for LLM_API_KEY.",
    )
    gemini_api_key: str | None = Field(
        default=None,
        alias="GEMINI_API_KEY",
        description="Google Gemini API key when LLM_PROVIDER=gemini.",
    )
    llm_provider: str = Field(
        default="auto",
        alias="LLM_PROVIDER",
        description="LLM adapter: auto|openai|gemini|demo (auto follows DEMO_MODE).",
    )
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_timeout_seconds: float = Field(
        default=15.0, gt=0, alias="LLM_TIMEOUT_SECONDS"
    )
    llm_max_tokens: int = Field(default=800, ge=1, le=4000, alias="LLM_MAX_TOKENS")
    llm_enabled: bool = Field(default=True, alias="LLM_ENABLED")
    llm_max_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        alias="LLM_MAX_RETRIES",
        description="Bounded corrective retries after schema validation failure.",
    )
    # Daypart → clock windows (deterministic; LLM must not invent boundaries)
    daypart_early_morning: str = Field(default="06:00-09:00", alias="DAYPART_EARLY_MORNING")
    daypart_morning: str = Field(default="09:00-12:00", alias="DAYPART_MORNING")
    daypart_afternoon: str = Field(default="12:00-16:00", alias="DAYPART_AFTERNOON")
    daypart_evening: str = Field(default="16:00-20:00", alias="DAYPART_EVENING")
    daypart_late_evening: str = Field(default="20:00-22:00", alias="DAYPART_LATE_EVENING")
    # Qualitative break frequency → break_every_minutes
    break_every_minutes_high_freq: int = Field(
        default=120, alias="BREAK_EVERY_MINUTES_HIGH_FREQ"
    )
    break_every_minutes_low_freq: int = Field(
        default=240, alias="BREAK_EVERY_MINUTES_LOW_FREQ"
    )
    # Weather sensitivity multipliers for Phase 8 VisitScore (LOW/MEDIUM/HIGH)
    weather_sensitivity_low: float = Field(default=0.5, alias="WEATHER_SENSITIVITY_LOW")
    weather_sensitivity_medium: float = Field(
        default=1.0, alias="WEATHER_SENSITIVITY_MEDIUM"
    )
    weather_sensitivity_high: float = Field(default=1.5, alias="WEATHER_SENSITIVITY_HIGH")

    # --- Optimization engine configuration (no magic numbers in algorithm code) ---
    tsp_bitmask_max_n: int = Field(
        default=12,
        ge=1,
        le=20,
        alias="TSP_BITMASK_MAX_N",
        description="Maximum number of locations for which exact DP+Bitmask TSP is used. "
        "Above this, heuristic Nearest Neighbor + 2-opt is used instead.",
    )
    multi_stop_max_n: int = Field(
        default=100,
        ge=2,
        le=250,
        alias="MULTI_STOP_MAX_N",
        description="Hard upper bound on multi-stop problem size accepted by the API.",
    )
    two_opt_max_iterations: int = Field(
        default=1000, ge=1, le=100_000, alias="TWO_OPT_MAX_ITERATIONS"
    )
    astar_max_speed_kmh: float = Field(
        default=120.0,
        gt=0,
        alias="ASTAR_MAX_SPEED_KMH",
        description="Upper-bound travel speed used by the A* travel-time heuristic "
        "to keep estimates admissible.",
    )

    # --- Provider request tuning (applies to all real external-provider HTTP calls) ---
    provider_request_timeout_seconds: float = Field(
        default=5.0, gt=0, alias="PROVIDER_REQUEST_TIMEOUT_SECONDS"
    )
    provider_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        alias="PROVIDER_MAX_RETRIES",
        description="Extra HTTP attempts after the first try for transient 429/5xx/timeouts.",
    )
    google_routes_cost_per_km: float = Field(
        default=18.0,
        alias="GOOGLE_ROUTES_COST_PER_KM",
        description="Synthetic per-km cost applied when Google Routes does not "
        "return a monetary cost (needed for COST weight optimization).",
    )

    # --- Place search defaults (configuration-driven, not hardcoded per-call) ---
    place_search_default_radius_meters: int = Field(
        default=5000, alias="PLACE_SEARCH_DEFAULT_RADIUS_METERS"
    )
    place_search_max_radius_meters: int = Field(
        default=50000, alias="PLACE_SEARCH_MAX_RADIUS_METERS"
    )
    place_search_default_limit: int = Field(default=20, alias="PLACE_SEARCH_DEFAULT_LIMIT")
    place_search_max_limit: int = Field(default=50, alias="PLACE_SEARCH_MAX_LIMIT")

    # --- Phase 6 candidate selection (no magic numbers in selection code) ---
    candidate_ranking_top_n: int = Field(
        default=40,
        alias="CANDIDATE_RANKING_TOP_N",
        description="Max optional candidates retained after ranking before selection.",
    )
    selection_knapsack_max_n: int = Field(
        default=20,
        alias="SELECTION_KNAPSACK_MAX_N",
        description="Use exact 0/1 knapsack when optional-candidate count ≤ this.",
    )
    price_level_cost_unit: float = Field(
        default=250.0,
        alias="PRICE_LEVEL_COST_UNIT",
        description="Approximate monetary units per provider price_level step (demo).",
    )
    default_visit_duration_minutes: int = Field(
        default=60, alias="DEFAULT_VISIT_DURATION_MINUTES"
    )
    score_weight_interest: float = Field(default=0.35, alias="SCORE_WEIGHT_INTEREST")
    score_weight_rating: float = Field(default=0.20, alias="SCORE_WEIGHT_RATING")
    score_weight_popularity: float = Field(default=0.15, alias="SCORE_WEIGHT_POPULARITY")
    score_weight_proximity: float = Field(default=0.15, alias="SCORE_WEIGHT_PROXIMITY")
    score_weight_priority: float = Field(default=0.15, alias="SCORE_WEIGHT_PRIORITY")
    travel_overhead_minutes_per_km: float = Field(
        default=2.5,
        alias="TRAVEL_OVERHEAD_MINUTES_PER_KM",
        description="Approximate travel overhead used during selection (not live routing).",
    )

    # --- Phase 7 scheduling (no magic numbers in scheduler loops) ---
    meal_breakfast_minutes: int = Field(default=30, alias="MEAL_BREAKFAST_MINUTES")
    meal_lunch_minutes: int = Field(default=60, alias="MEAL_LUNCH_MINUTES")
    meal_dinner_minutes: int = Field(default=60, alias="MEAL_DINNER_MINUTES")
    break_duration_minutes: int = Field(default=20, alias="BREAK_DURATION_MINUTES")
    break_every_minutes: int = Field(default=180, alias="BREAK_EVERY_MINUTES")
    max_wait_for_opening_minutes: float = Field(
        default=90.0, alias="MAX_WAIT_FOR_OPENING_MINUTES"
    )
    schedule_weight_opening_hours: float = Field(
        default=0.25, alias="SCHEDULE_WEIGHT_OPENING_HOURS"
    )
    schedule_weight_preferred_hours: float = Field(
        default=0.15, alias="SCHEDULE_WEIGHT_PREFERRED_HOURS"
    )
    schedule_weight_avoided_hours: float = Field(
        default=0.20, alias="SCHEDULE_WEIGHT_AVOIDED_HOURS"
    )
    schedule_weight_utilization: float = Field(
        default=0.15, alias="SCHEDULE_WEIGHT_UTILIZATION"
    )
    schedule_weight_travel_efficiency: float = Field(
        default=0.15, alias="SCHEDULE_WEIGHT_TRAVEL_EFFICIENCY"
    )
    schedule_weight_meal_compatibility: float = Field(
        default=0.05, alias="SCHEDULE_WEIGHT_MEAL_COMPATIBILITY"
    )
    schedule_weight_continuity: float = Field(
        default=0.05, alias="SCHEDULE_WEIGHT_CONTINUITY"
    )

    # --- Phase 8 weather scoring (no magic numbers in engines) ---
    comfortable_min_temperature_c: float = Field(
        default=18.0, alias="COMFORTABLE_MIN_TEMPERATURE_C"
    )
    comfortable_max_temperature_c: float = Field(
        default=32.0, alias="COMFORTABLE_MAX_TEMPERATURE_C"
    )
    extreme_heat_threshold_c: float = Field(
        default=38.0, alias="EXTREME_HEAT_THRESHOLD_C"
    )
    extreme_cold_threshold_c: float = Field(
        default=5.0, alias="EXTREME_COLD_THRESHOLD_C"
    )
    visit_score_weight_preference: float = Field(
        default=0.20, alias="VISIT_SCORE_WEIGHT_PREFERENCE"
    )
    visit_score_weight_weather: float = Field(
        default=0.35, alias="VISIT_SCORE_WEIGHT_WEATHER"
    )
    visit_score_weight_time_window: float = Field(
        default=0.20, alias="VISIT_SCORE_WEIGHT_TIME_WINDOW"
    )
    visit_score_weight_comfort: float = Field(
        default=0.15, alias="VISIT_SCORE_WEIGHT_COMFORT"
    )
    visit_score_weight_opening_hours: float = Field(
        default=0.10, alias="VISIT_SCORE_WEIGHT_OPENING_HOURS"
    )
    min_weather_reschedule_improvement: float = Field(
        default=0.12,
        alias="MIN_WEATHER_RESCHEDULE_IMPROVEMENT",
        description="Minimum VisitScore gain required to move a stop.",
    )
    weather_candidate_step_minutes: int = Field(
        default=60, alias="WEATHER_CANDIDATE_STEP_MINUTES"
    )

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def resolved_google_routes_api_key(self) -> str | None:
        """Prefer GOOGLE_ROUTES_API_KEY; accept GOOGLE_MAPS_API_KEY as alias."""
        return self.google_routes_api_key or self.google_maps_api_key

    @property
    def resolved_openai_api_key(self) -> str | None:
        """Prefer OPENAI_API_KEY; accept LLM_API_KEY as alias."""
        return self.openai_api_key or self.llm_api_key

    @field_validator(
        "daypart_early_morning",
        "daypart_morning",
        "daypart_afternoon",
        "daypart_evening",
        "daypart_late_evening",
    )
    @classmethod
    def _validate_daypart(cls, value: str) -> str:
        left, _, right = value.strip().replace("–", "-").partition("-")
        if not left or not right:
            raise ValueError("daypart windows must be HH:MM-HH:MM")
        for part in (left.strip(), right.strip()):
            hours, _, minutes = part.partition(":")
            if not hours.isdigit() or not minutes.isdigit():
                raise ValueError(f"invalid daypart time '{part}'")
            h, m = int(hours), int(minutes)
            if not (0 <= h <= 23 and 0 <= m <= 59):
                raise ValueError(f"daypart time out of range: '{part}'")
        return value

    @model_validator(mode="after")
    def _production_guards(self) -> Self:
        """Fail fast on clearly unsafe production combinations."""
        if self.environment == "production" and self.demo_mode:
            raise ValueError(
                "DEMO_MODE=true is not allowed when ENVIRONMENT=production. "
                "Set DEMO_MODE=false and configure provider credentials."
            )
        return self

    def daypart_window_map(self) -> dict[str, tuple[str, str]]:
        """Configured daypart → (start, end) HH:MM pairs."""

        def split(value: str) -> tuple[str, str]:
            left, right = value.strip().replace("–", "-").split("-", 1)
            return left.strip(), right.strip()

        return {
            "early_morning": split(self.daypart_early_morning),
            "morning": split(self.daypart_morning),
            "afternoon": split(self.daypart_afternoon),
            "evening": split(self.daypart_evening),
            "late_evening": split(self.daypart_late_evening),
        }


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (singleton for the process lifetime)."""
    return Settings()
