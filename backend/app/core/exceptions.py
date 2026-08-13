"""Application-wide exception hierarchy.

Domain/service code should raise these instead of generic exceptions so the
API layer can translate them into safe, consistent error responses without
leaking internals (see spec section 41, Security -- safe error messages).
"""

from __future__ import annotations


class AppError(Exception):
    """Base class for all application-raised errors."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AppError):
    status_code = 404
    error_code = "not_found"


class ValidationAppError(AppError):
    status_code = 422
    error_code = "validation_error"


class InfeasiblePlanError(AppError):
    """Raised when no itinerary can satisfy the required constraint set.

    Carries structured details (required locations, time/budget deficits,
    conflicting constraints) so the API/UI can render relaxation options
    instead of a generic failure (see spec section 10).
    """

    status_code = 409
    error_code = "infeasible_plan"


class ProviderUnavailableError(AppError):
    """Raised when an external provider (Places/Routes/Weather/LLM) fails.

    Services catch this and degrade gracefully rather than failing the whole
    planning request (see spec section 39, Error Handling).
    """

    status_code = 503
    error_code = "provider_unavailable"


class RateLimitedError(ProviderUnavailableError):
    """Raised when an external provider returns HTTP 429.

    Subclasses ProviderUnavailableError so weather/LLM services still degrade
    gracefully, while the API returns HTTP 429 with a clear retry message.
    """

    status_code = 429
    error_code = "rate_limited"
