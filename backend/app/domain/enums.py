"""Core domain enumerations shared across services, providers, and the API.

These are first-class backend concepts -- not frontend-only string unions --
so the optimization engine and persistence layer can rely on them being
validated and consistent everywhere they appear.
"""

from __future__ import annotations

from enum import StrEnum


class PlacePriority(StrEnum):
    """Classification of why a place is part of a trip.

    This is the core domain concept requested by the product spec: the
    optimizer (introduced in later phases) must treat these differently --
    MUST_VISIT places are near-mandatory, NICE_TO_HAVE places are included
    opportunistically, and DISCOVERED places are the optimizer's own
    suggestions. Phase 2 only defines and validates this classification;
    it does not yet feed into any optimization decision.
    """

    MUST_VISIT = "MUST_VISIT"
    NICE_TO_HAVE = "NICE_TO_HAVE"
    DISCOVERED = "DISCOVERED"


class IndoorOutdoor(StrEnum):
    """Whether a place is primarily an indoor, outdoor, or mixed experience.

    Consumed by the weather-aware scoring engine (Phase 8) -- e.g. an
    OUTDOOR place scores lower during high rain probability.
    UNKNOWN is treated neutrally (never assumed outdoor).
    """

    INDOOR = "INDOOR"
    OUTDOOR = "OUTDOOR"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


class LocationSource(StrEnum):
    """How a `Location` was captured, per the product's location-input spec."""

    SEARCH = "SEARCH"
    MANUAL = "MANUAL"
    MAP_SELECTION = "MAP_SELECTION"
    GOOGLE_MAPS_URL = "GOOGLE_MAPS_URL"
    COORDINATES = "COORDINATES"


class ProviderName(StrEnum):
    """Identifies which adapter produced a normalized domain object."""

    DEMO = "demo"
    GOOGLE = "google"


class TravelMode(StrEnum):
    """Transportation mode for route legs and graph edges."""

    DRIVING = "DRIVING"
    WALKING = "WALKING"
    TRANSIT = "TRANSIT"
    CYCLING = "CYCLING"
    UNKNOWN = "UNKNOWN"
