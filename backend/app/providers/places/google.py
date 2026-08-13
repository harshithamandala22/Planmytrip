"""Google Places / Geocoding provider adapter.

Uses the classic Places + Geocoding HTTP APIs with the shared retry helper.
Normalized domain models leave this module; API keys never appear in logs
or error details. DEMO_MODE selects DemoPlaceProvider instead.
"""

from __future__ import annotations

import hashlib
import json
from datetime import time
from typing import Any

import httpx

from app.core.cache import cache_get, cache_set
from app.core.exceptions import (
    NotFoundError,
    ProviderUnavailableError,
    RateLimitedError,
    ValidationAppError,
)
from app.core.logging import get_logger
from app.domain.enums import IndoorOutdoor, LocationSource, PlacePriority, ProviderName
from app.domain.geo import Coordinates
from app.domain.location import Location, LocationCreate
from app.domain.opening_hours import DayOfWeek, OpeningHours, TimePeriod
from app.domain.place import Place, PlaceCreate
from app.providers.http_retry import request_with_retries

logger = get_logger(__name__)

_GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
_NEARBY_URL = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
_TEXT_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"
_DETAILS_URL = "https://maps.googleapis.com/maps/api/place/details/json"

_DETAILS_FIELDS = (
    "place_id,name,geometry/location,formatted_address,types,rating,"
    "user_ratings_total,price_level,opening_hours,wheelchair_accessible_entrance"
)

_OUTDOOR_TYPES = frozenset(
    {
        "park",
        "natural_feature",
        "campground",
        "zoo",
        "amusement_park",
        "beach",
    }
)
_INDOOR_TYPES = frozenset(
    {
        "museum",
        "art_gallery",
        "library",
        "aquarium",
        "shopping_mall",
        "movie_theater",
    }
)


class GooglePlaceProvider:
    """Production PlaceProvider adapter for Google Places + Geocoding."""

    def __init__(
        self,
        *,
        api_key: str | None,
        timeout_seconds: float = 5.0,
        cache_ttl_seconds: int = 3600,
        max_retries: int = 2,
        default_visit_duration_minutes: int = 60,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self._timeout_seconds = timeout_seconds
        self._cache_ttl_seconds = cache_ttl_seconds
        self._max_retries = max_retries
        self._default_visit_duration_minutes = default_visit_duration_minutes
        self._http_client = http_client

    @property
    def name(self) -> str:
        return ProviderName.GOOGLE.value

    async def resolve_location(self, query: str) -> Location:
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationAppError(
                "Location query must not be empty.",
                details={"field": "query"},
            )
        self._ensure_ready("resolve_location")
        cache_key = self._cache_key("geocode", cleaned.lower())
        cached = await cache_get(cache_key)
        if cached:
            payload = json.loads(cached)
            return Location.model_validate(payload)

        data = await self._get_json(
            _GEOCODE_URL,
            params={"address": cleaned, "key": self._api_key or ""},
            operation="resolve_location",
        )
        results = data.get("results")
        if not isinstance(results, list) or not results:
            raise NotFoundError(
                f"Unable to resolve location '{cleaned}'.",
                details={"query": cleaned},
            )
        first = results[0]
        loc = first.get("geometry", {}).get("location", {})
        try:
            lat = float(loc["lat"])
            lng = float(loc["lng"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderUnavailableError(
                "Location provider returned malformed coordinates.",
                details={"provider": self.name, "operation": "resolve_location"},
            ) from exc

        place_id = str(first.get("place_id") or f"geocode:{cleaned.lower()}")
        created = LocationCreate(
            name=str(first.get("formatted_address") or cleaned),
            latitude=lat,
            longitude=lng,
            address=str(first.get("formatted_address") or cleaned),
            provider=ProviderName.GOOGLE,
            provider_place_id=place_id,
            source=LocationSource.SEARCH,
        ).to_location()
        await cache_set(
            cache_key,
            created.model_dump_json(),
            ttl_seconds=self._cache_ttl_seconds,
        )
        return created

    async def search_places(
        self,
        *,
        location: Coordinates,
        query: str | None = None,
        category: str | None = None,
        radius_meters: int = 5000,
        limit: int = 20,
    ) -> list[Place]:
        if radius_meters <= 0:
            raise ValidationAppError(
                "radius_meters must be positive.",
                details={"radius_meters": radius_meters},
            )
        if limit <= 0:
            raise ValidationAppError("limit must be positive.", details={"limit": limit})
        self._ensure_ready("search_places")

        cache_key = self._cache_key(
            "search",
            f"{location.latitude:.4f},{location.longitude:.4f}|{query or ''}|{category or ''}|{radius_meters}|{limit}",
        )
        cached = await cache_get(cache_key)
        if cached:
            payload = json.loads(cached)
            return [Place.model_validate(item) for item in payload]

        params: dict[str, str | int] = {
            "key": self._api_key or "",
            "location": f"{location.latitude},{location.longitude}",
            "radius": min(radius_meters, 50000),
        }
        url = _NEARBY_URL
        if query:
            url = _TEXT_URL
            params["query"] = query
            if category:
                params["query"] = f"{query} {category}"
        elif category:
            params["type"] = category.lower().replace(" ", "_")

        data = await self._get_json(url, params=params, operation="search_places")
        results = data.get("results")
        if not isinstance(results, list):
            raise ProviderUnavailableError(
                "Place search returned a malformed response.",
                details={"provider": self.name, "operation": "search_places"},
            )

        places: list[Place] = []
        for item in results[:limit]:
            if not isinstance(item, dict):
                continue
            place = self._place_from_result(item)
            if place is not None:
                places.append(place)

        await cache_set(
            cache_key,
            json.dumps([p.model_dump(mode="json") for p in places]),
            ttl_seconds=self._cache_ttl_seconds,
        )
        return places

    async def resolve_place(
        self,
        *,
        query: str | None = None,
        provider_place_id: str | None = None,
        coordinates: Coordinates | None = None,
        near: Coordinates | None = None,
    ) -> Place:
        self._ensure_ready("resolve_place")
        if provider_place_id:
            return await self.get_place_details(provider_place_id)

        if coordinates is not None:
            nearby = await self.search_places(
                location=coordinates,
                query=query,
                radius_meters=250,
                limit=1,
            )
            if nearby:
                return nearby[0]
            raise NotFoundError(
                "Unable to resolve place near the given coordinates.",
                details={"latitude": coordinates.latitude, "longitude": coordinates.longitude},
            )

        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationAppError(
                "Provide a place query or provider_place_id.",
                details={"field": "query"},
            )
        # Text search works without a hard location; optional `near` biases results.
        params: dict[str, str | int] = {
            "key": self._api_key or "",
            "query": cleaned,
        }
        if near is not None:
            params["location"] = f"{near.latitude},{near.longitude}"
            params["radius"] = 50000
        data = await self._get_json(_TEXT_URL, params=params, operation="resolve_place")
        results = data.get("results")
        if not isinstance(results, list) or not results:
            raise NotFoundError(
                f"Unable to resolve place '{cleaned}'.",
                details={"query": cleaned},
            )
        place = self._place_from_result(results[0])
        if place is None:
            raise NotFoundError(
                f"Unable to resolve place '{cleaned}'.",
                details={"query": cleaned},
            )
        return place

    async def get_place_details(self, provider_place_id: str) -> Place:
        cleaned = (provider_place_id or "").strip()
        if not cleaned:
            raise ValidationAppError(
                "provider_place_id must not be empty.",
                details={"field": "provider_place_id"},
            )
        self._ensure_ready("get_place_details")
        cache_key = self._cache_key("details", cleaned)
        cached = await cache_get(cache_key)
        if cached:
            return Place.model_validate(json.loads(cached))

        data = await self._get_json(
            _DETAILS_URL,
            params={
                "place_id": cleaned,
                "fields": _DETAILS_FIELDS,
                "key": self._api_key or "",
            },
            operation="get_place_details",
        )
        result = data.get("result")
        if not isinstance(result, dict):
            raise NotFoundError(
                "Place details were not found.",
                details={"provider_place_id": cleaned},
            )
        place = self._place_from_result(result)
        if place is None:
            raise NotFoundError(
                "Place details were not found.",
                details={"provider_place_id": cleaned},
            )
        await cache_set(
            cache_key,
            place.model_dump_json(),
            ttl_seconds=self._cache_ttl_seconds,
        )
        return place

    def _ensure_ready(self, operation: str) -> None:
        if not self._api_key:
            raise ProviderUnavailableError(
                "Google Places API key is not configured.",
                details={
                    "provider": self.name,
                    "operation": operation,
                    "hint": "Set GOOGLE_PLACES_API_KEY or enable DEMO_MODE=true.",
                },
            )

    async def _get_json(
        self,
        url: str,
        *,
        params: dict[str, str | int],
        operation: str,
    ) -> dict[str, Any]:
        async def send() -> httpx.Response:
            if self._http_client is not None:
                return await self._http_client.get(url, params=params)
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                return await client.get(url, params=params)

        try:
            response = await request_with_retries(
                send, max_attempts=1 + max(0, self._max_retries)
            )
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                "Place provider timed out.",
                details={"provider": self.name, "operation": operation, "reason": "timeout"},
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                "Place provider is currently unavailable.",
                details={
                    "provider": self.name,
                    "operation": operation,
                    "reason": "transport_error",
                },
            ) from exc

        if response.status_code == 429:
            raise RateLimitedError(
                "Place provider rate limit exceeded. Please retry shortly.",
                details={"provider": self.name, "operation": operation},
            )
        if response.status_code in {401, 403}:
            raise ProviderUnavailableError(
                "Place provider rejected the configured API key.",
                details={
                    "provider": self.name,
                    "operation": operation,
                    "reason": "invalid_api_key",
                },
            )
        if response.status_code >= 400:
            raise ProviderUnavailableError(
                "Place provider request failed.",
                details={
                    "provider": self.name,
                    "operation": operation,
                    "reason": "http_error",
                },
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderUnavailableError(
                "Place provider returned malformed JSON.",
                details={"provider": self.name, "operation": operation},
            ) from exc

        if not isinstance(data, dict):
            raise ProviderUnavailableError(
                "Place provider returned malformed JSON.",
                details={"provider": self.name, "operation": operation},
            )

        status = str(data.get("status") or "")
        if status in {"OK", "ZERO_RESULTS"}:
            return data
        if status in {"OVER_QUERY_LIMIT", "RESOURCE_EXHAUSTED"}:
            raise RateLimitedError(
                "Place provider rate limit or quota was exceeded.",
                details={"provider": self.name, "operation": operation},
            )
        if status in {"REQUEST_DENIED", "INVALID_REQUEST"}:
            # Never echo Google error_message (may contain key hints).
            raise ProviderUnavailableError(
                "Place provider rejected the request.",
                details={
                    "provider": self.name,
                    "operation": operation,
                    "reason": status.lower(),
                },
            )
        if status == "NOT_FOUND":
            raise NotFoundError(
                "Place was not found.",
                details={"provider": self.name, "operation": operation},
            )
        raise ProviderUnavailableError(
            "Place provider is currently unavailable.",
            details={
                "provider": self.name,
                "operation": operation,
                "reason": status.lower() or "unknown",
            },
        )

    def _place_from_result(self, item: dict[str, Any]) -> Place | None:
        place_id = item.get("place_id")
        name = item.get("name")
        loc = item.get("geometry", {}).get("location", {})
        try:
            lat = float(loc["lat"])
            lng = float(loc["lng"])
        except (KeyError, TypeError, ValueError):
            return None
        if not place_id or not name:
            return None

        types = [str(t) for t in item.get("types", []) if isinstance(t, str)]
        rating = item.get("rating")
        popularity = None
        totals = item.get("user_ratings_total")
        if isinstance(totals, int) and totals > 0:
            popularity = min(1.0, totals / 5000.0)

        price_level = item.get("price_level")
        if not isinstance(price_level, int):
            price_level = None

        indoor_outdoor = IndoorOutdoor.UNKNOWN
        type_set = set(types)
        if type_set & _INDOOR_TYPES and not (type_set & _OUTDOOR_TYPES):
            indoor_outdoor = IndoorOutdoor.INDOOR
        elif type_set & _OUTDOOR_TYPES:
            indoor_outdoor = IndoorOutdoor.OUTDOOR

        accessibility: dict[str, bool | str] = {}
        if "wheelchair_accessible_entrance" in item:
            accessibility["wheelchair_accessible_entrance"] = bool(
                item["wheelchair_accessible_entrance"]
            )

        opening = self._parse_opening_hours(item.get("opening_hours"))

        return PlaceCreate(
            provider=ProviderName.GOOGLE,
            provider_place_id=str(place_id),
            name=str(name),
            latitude=lat,
            longitude=lng,
            address=str(item.get("formatted_address") or item.get("vicinity") or "")
            or None,
            categories=types[:8],
            rating=float(rating) if isinstance(rating, (int, float)) else None,
            popularity=popularity,
            price_level=price_level,
            estimated_visit_duration_minutes=self._default_visit_duration_minutes,
            indoor_outdoor=indoor_outdoor,
            accessibility=accessibility,
            opening_hours=opening,
            metadata={"source": "google_places"},
            default_priority=PlacePriority.DISCOVERED,
        ).to_place()

    def _parse_opening_hours(self, raw: Any) -> OpeningHours | None:
        if not isinstance(raw, dict):
            return None
        periods = raw.get("periods")
        if not isinstance(periods, list) or not periods:
            if raw.get("open_now") is True and not periods:
                return OpeningHours(is_24_hours=True)
            return None

        by_day: dict[DayOfWeek, list[TimePeriod]] = {}
        for period in periods:
            if not isinstance(period, dict):
                continue
            open_info = period.get("open")
            close_info = period.get("close")
            if not isinstance(open_info, dict):
                continue
            try:
                # Google: 0=Sunday … 6=Saturday; our DayOfWeek: 0=Monday … 6=Sunday.
                google_day = int(open_info["day"])
                day = DayOfWeek((google_day + 6) % 7)
                opens = _parse_google_clock(open_info)
                if isinstance(close_info, dict):
                    closes = _parse_google_clock(close_info)
                else:
                    # Open 24 hours that day
                    return OpeningHours(is_24_hours=True)
                if closes <= opens:
                    continue
                by_day.setdefault(day, []).append(TimePeriod(opens=opens, closes=closes))
            except (KeyError, TypeError, ValueError):
                continue
        if not by_day:
            return None
        return OpeningHours(periods_by_day=by_day)

    def _cache_key(self, kind: str, material: str) -> str:
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]
        return f"places:google:{kind}:{digest}"


def _parse_google_clock(part: dict[str, Any]) -> time:
    """Parse classic ``time`` (HHMM) or hour/minute fields."""
    if "hour" in part:
        return time(int(part["hour"]), int(part.get("minute", 0)))
    raw = str(part.get("time", "0000")).zfill(4)
    return time(int(raw[:2]), int(raw[2:4]))
