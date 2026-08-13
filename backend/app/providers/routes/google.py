"""Google Routes API provider adapter.

Calls Google's Routes API (`computeRoutes` / `computeRouteMatrix`) and
normalizes responses into domain ``RouteLeg`` / ``RouteMatrix`` objects.

Google-specific JSON never leaves this module. Missing keys, HTTP failures,
quota errors, and malformed payloads map onto the application exception
hierarchy with safe, user-facing messages (no raw provider bodies, no keys).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx

from app.core.cache import cache_get, cache_set
from app.core.exceptions import (
    ProviderUnavailableError,
    RateLimitedError,
    ValidationAppError,
)
from app.core.logging import get_logger
from app.domain.enums import ProviderName, TravelMode
from app.domain.geo_path import GeometrySource, decode_google_polyline
from app.domain.place import Place
from app.domain.route import RouteLeg, RouteMatrix
from app.providers.http_retry import request_with_retries

logger = get_logger(__name__)

_ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
_MATRIX_URL = "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"

_ROUTE_FIELD_MASK = "routes.duration,routes.distanceMeters,routes.polyline.encodedPolyline"
_MATRIX_FIELD_MASK = (
    "originIndex,destinationIndex,status,condition,distanceMeters,duration"
)

_TRAVEL_MODE_MAP: dict[TravelMode, str] = {
    TravelMode.DRIVING: "DRIVE",
    TravelMode.WALKING: "WALK",
    TravelMode.CYCLING: "BICYCLE",
    TravelMode.TRANSIT: "TRANSIT",
}


class GoogleRouteProvider:
    """Production RouteProvider adapter for Google Routes."""

    def __init__(
        self,
        *,
        api_key: str | None,
        timeout_seconds: float = 5.0,
        cache_ttl_seconds: int = 3600,
        cost_per_km: float = 18.0,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self._timeout_seconds = timeout_seconds
        self._cache_ttl_seconds = cache_ttl_seconds
        self._cost_per_km = cost_per_km
        self._max_retries = max_retries
        self._http_client = http_client

    @property
    def name(self) -> str:
        return ProviderName.GOOGLE.value

    async def compute_route_matrix(
        self,
        origins: list[Place],
        destinations: list[Place],
        *,
        travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> RouteMatrix:
        self._ensure_ready()
        if not origins or not destinations:
            raise ValidationAppError(
                "Origins and destinations are required to compute a route matrix.",
                details={
                    "origin_count": len(origins),
                    "destination_count": len(destinations),
                },
            )

        google_mode = self._map_travel_mode(travel_mode)
        cache_key = self._matrix_cache_key(origins, destinations, google_mode)
        if self._cache_ttl_seconds > 0:
            cached = await cache_get(cache_key)
            if cached is not None:
                return self._matrix_from_cache_payload(cached, travel_mode)

        payload = {
            "origins": [self._waypoint(place) for place in origins],
            "destinations": [self._waypoint(place) for place in destinations],
            "travelMode": google_mode,
        }
        # TRAFFIC_AWARE is unsupported for some modes; only set for driving.
        if google_mode == "DRIVE":
            payload["routingPreference"] = "TRAFFIC_AWARE"

        elements = await self._post_matrix(payload)
        legs = self._normalize_matrix_elements(
            elements,
            origins=origins,
            destinations=destinations,
            travel_mode=travel_mode,
        )

        seen: dict[str, None] = {}
        for place in [*origins, *destinations]:
            seen[str(place.id)] = None
        matrix = RouteMatrix(legs=tuple(legs), place_ids=tuple(seen.keys()))

        if self._cache_ttl_seconds > 0:
            await cache_set(
                cache_key,
                self._matrix_to_cache_payload(matrix),
                ttl_seconds=self._cache_ttl_seconds,
            )
        logger.info(
            "google_route_matrix_computed",
            origins=len(origins),
            destinations=len(destinations),
            legs=len(legs),
            travel_mode=travel_mode.value,
        )
        return matrix

    async def build_matrix(
        self,
        places: list[Place],
        *,
        travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> RouteMatrix:
        if len(places) < 2:
            raise ValidationAppError(
                "At least two places are required to build a route matrix.",
                details={"place_count": len(places)},
            )
        unique: dict[str, Place] = {}
        for place in places:
            unique[str(place.id)] = place
        ordered = list(unique.values())
        return await self.compute_route_matrix(
            ordered, ordered, travel_mode=travel_mode
        )

    async def compute_route(
        self,
        origin: Place,
        destination: Place,
        *,
        travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> RouteLeg:
        """Single OD route via computeRoutes (normalized to RouteLeg)."""
        self._ensure_ready()
        if str(origin.id) == str(destination.id):
            raise ValidationAppError(
                "Origin and destination must be distinct for a route request.",
                details={"place_id": str(origin.id)},
            )

        google_mode = self._map_travel_mode(travel_mode)
        cache_key = self._route_cache_key(origin, destination, google_mode)
        if self._cache_ttl_seconds > 0:
            cached = await cache_get(cache_key)
            if cached is not None:
                data = json.loads(cached)
                geom = tuple(
                    (float(p[0]), float(p[1])) for p in data.get("geometry", [])
                )
                return RouteLeg(
                    origin_place_id=str(origin.id),
                    destination_place_id=str(destination.id),
                    distance_km=float(data["distance_km"]),
                    travel_time_minutes=float(data["travel_time_minutes"]),
                    cost=float(data["cost"]),
                    travel_mode=travel_mode,
                    geometry=geom,
                    geometry_source=str(
                        data.get("geometry_source", GeometrySource.NONE.value)
                    ),
                )

        body: dict[str, Any] = {
            "origin": self._waypoint(origin)["waypoint"],
            "destination": self._waypoint(destination)["waypoint"],
            "travelMode": google_mode,
        }
        if google_mode == "DRIVE":
            body["routingPreference"] = "TRAFFIC_AWARE"

        data = await self._post_json(
            _ROUTES_URL,
            body,
            field_mask=_ROUTE_FIELD_MASK,
            operation="compute_route",
        )
        routes = data.get("routes")
        if not isinstance(routes, list) or not routes:
            raise ProviderUnavailableError(
                "Google Routes returned no route for the requested places.",
                details={"provider": self.name, "operation": "compute_route"},
            )

        first = routes[0]
        if not isinstance(first, dict):
            raise ProviderUnavailableError(
                "Google Routes returned a malformed route response.",
                details={"provider": self.name, "operation": "compute_route"},
            )

        distance_km, travel_time_minutes = self._parse_distance_duration(first)
        cost = round(distance_km * self._cost_per_km, 2)
        geometry: tuple[tuple[float, float], ...] = ()
        geometry_source = GeometrySource.NONE.value
        polyline = first.get("polyline")
        if isinstance(polyline, dict):
            encoded = polyline.get("encodedPolyline")
            if isinstance(encoded, str) and encoded:
                geometry = decode_google_polyline(encoded)
                if geometry:
                    geometry_source = GeometrySource.PROVIDER.value
        leg = RouteLeg(
            origin_place_id=str(origin.id),
            destination_place_id=str(destination.id),
            distance_km=distance_km,
            travel_time_minutes=travel_time_minutes,
            cost=cost,
            travel_mode=travel_mode,
            geometry=geometry,
            geometry_source=geometry_source,
        )
        if self._cache_ttl_seconds > 0:
            await cache_set(
                cache_key,
                json.dumps(
                    {
                        "distance_km": leg.distance_km,
                        "travel_time_minutes": leg.travel_time_minutes,
                        "cost": leg.cost,
                        "geometry": [list(p) for p in leg.geometry],
                        "geometry_source": leg.geometry_source,
                    }
                ),
                ttl_seconds=self._cache_ttl_seconds,
            )
        return leg

    def _ensure_ready(self) -> None:
        if not self._api_key:
            raise ProviderUnavailableError(
                "Google Routes API key is not configured. Live routing is unavailable.",
                details={
                    "provider": self.name,
                    "hint": "Set GOOGLE_ROUTES_API_KEY (or GOOGLE_MAPS_API_KEY) "
                    "or enable DEMO_MODE=true.",
                },
            )

    def _map_travel_mode(self, travel_mode: TravelMode) -> str:
        mapped = _TRAVEL_MODE_MAP.get(travel_mode)
        if mapped is None:
            raise ValidationAppError(
                f"Unsupported travel mode for Google Routes: {travel_mode.value}",
                details={"travel_mode": travel_mode.value, "provider": self.name},
            )
        return mapped

    @staticmethod
    def _waypoint(place: Place) -> dict[str, Any]:
        try:
            lat = float(place.latitude)
            lng = float(place.longitude)
        except (TypeError, ValueError) as exc:
            raise ValidationAppError(
                "Invalid origin or destination coordinates for routing.",
                details={"place_id": str(place.id)},
            ) from exc
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
            raise ValidationAppError(
                "Invalid origin or destination coordinates for routing.",
                details={"place_id": str(place.id)},
            )
        return {
            "waypoint": {
                "location": {
                    "latLng": {
                        "latitude": lat,
                        "longitude": lng,
                    }
                }
            }
        }

    async def _post_matrix(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        data = await self._post_json(
            _MATRIX_URL,
            payload,
            field_mask=_MATRIX_FIELD_MASK,
            operation="compute_route_matrix",
        )
        # Google may return a bare list or {"elements": [...]} depending on client.
        if isinstance(data, list):
            elements = data
        elif isinstance(data, dict):
            maybe = data.get("elements") or data.get("routeMatrix") or data
            if isinstance(maybe, list):
                elements = maybe
            else:
                raise ProviderUnavailableError(
                    "Google Routes returned a malformed route matrix response.",
                    details={"provider": self.name, "operation": "compute_route_matrix"},
                )
        else:
            raise ProviderUnavailableError(
                "Google Routes returned a malformed route matrix response.",
                details={"provider": self.name, "operation": "compute_route_matrix"},
            )

        normalized: list[dict[str, Any]] = []
        for item in elements:
            if isinstance(item, dict):
                normalized.append(item)
        return normalized

    async def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        field_mask: str,
        operation: str,
    ) -> Any:
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": self._api_key or "",
            "X-Goog-FieldMask": field_mask,
        }

        async def send() -> httpx.Response:
            if self._http_client is not None:
                return await self._http_client.post(url, json=payload, headers=headers)
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                return await client.post(url, json=payload, headers=headers)

        try:
            response = await request_with_retries(
                send, max_attempts=1 + max(0, self._max_retries)
            )
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                "Google Routes request timed out. Live routing is temporarily unavailable.",
                details={"provider": self.name, "operation": operation, "reason": "timeout"},
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                "Google Routes is currently unavailable.",
                details={
                    "provider": self.name,
                    "operation": operation,
                    "reason": "transport_error",
                },
            ) from exc

        return self._parse_http_response(response, operation=operation)

    def _parse_http_response(self, response: httpx.Response, *, operation: str) -> Any:
        status = response.status_code
        if status == 200:
            try:
                return response.json()
            except ValueError as exc:
                raise ProviderUnavailableError(
                    "Google Routes returned a malformed response.",
                    details={"provider": self.name, "operation": operation},
                ) from exc

        # Never include response bodies or API keys in raised details.
        reason = "http_error"
        message = "Google Routes is currently unavailable."
        if status in {401, 403}:
            reason = "invalid_api_key"
            message = (
                "Google Routes rejected the configured API key. "
                "Live routing is unavailable."
            )
        elif status == 400:
            reason = "invalid_request"
            message = "The routing request was rejected as invalid."
            raise ValidationAppError(
                message,
                details={"provider": self.name, "operation": operation, "reason": reason},
            )
        elif status == 429:
            raise RateLimitedError(
                "Google Routes rate limit or quota was exceeded. "
                "Please retry shortly.",
                details={
                    "provider": self.name,
                    "operation": operation,
                    "reason": "rate_limited",
                },
            )
        elif status >= 500:
            reason = "provider_error"

        raise ProviderUnavailableError(
            message,
            details={"provider": self.name, "operation": operation, "reason": reason},
        )

    def _normalize_matrix_elements(
        self,
        elements: list[dict[str, Any]],
        *,
        origins: list[Place],
        destinations: list[Place],
        travel_mode: TravelMode,
    ) -> list[RouteLeg]:
        legs: list[RouteLeg] = []
        for element in elements:
            try:
                origin_index = int(element["originIndex"])
                destination_index = int(element["destinationIndex"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ProviderUnavailableError(
                    "Google Routes returned a malformed route matrix element.",
                    details={"provider": self.name, "operation": "compute_route_matrix"},
                ) from exc

            if not (0 <= origin_index < len(origins)):
                continue
            if not (0 <= destination_index < len(destinations)):
                continue
            origin = origins[origin_index]
            destination = destinations[destination_index]
            if str(origin.id) == str(destination.id):
                continue

            status = element.get("status")
            if isinstance(status, dict) and status.get("code") not in (None, 0, "OK"):
                # Skip unroutable pairs rather than failing the whole matrix.
                continue
            condition = element.get("condition")
            if condition is not None and str(condition) not in {
                "ROUTE_EXISTS",
                "RouteMatrixElementCondition.ROUTE_EXISTS",
            }:
                continue

            try:
                distance_km, travel_time_minutes = self._parse_distance_duration(element)
            except ProviderUnavailableError:
                continue

            legs.append(
                RouteLeg(
                    origin_place_id=str(origin.id),
                    destination_place_id=str(destination.id),
                    distance_km=distance_km,
                    travel_time_minutes=travel_time_minutes,
                    cost=round(distance_km * self._cost_per_km, 2),
                    travel_mode=travel_mode,
                )
            )
        return legs

    def _parse_distance_duration(self, payload: dict[str, Any]) -> tuple[float, float]:
        distance_meters = payload.get("distanceMeters")
        duration = payload.get("duration")
        if distance_meters is None or duration is None:
            raise ProviderUnavailableError(
                "Google Routes response was missing distance or duration.",
                details={"provider": self.name},
            )
        try:
            distance_km = round(float(distance_meters) / 1000.0, 4)
        except (TypeError, ValueError) as exc:
            raise ProviderUnavailableError(
                "Google Routes returned an invalid distance value.",
                details={"provider": self.name},
            ) from exc

        try:
            if isinstance(duration, str):
                # e.g. "123s"
                seconds = float(duration.rstrip("s"))
            elif isinstance(duration, (int, float)):
                seconds = float(duration)
            elif isinstance(duration, dict) and "seconds" in duration:
                seconds = float(duration["seconds"])
            else:
                raise ValueError("unsupported duration shape")
        except (TypeError, ValueError) as exc:
            raise ProviderUnavailableError(
                "Google Routes returned an invalid duration value.",
                details={"provider": self.name},
            ) from exc

        travel_time_minutes = round(seconds / 60.0, 2)
        if distance_km < 0 or travel_time_minutes < 0:
            raise ProviderUnavailableError(
                "Google Routes returned negative travel metrics.",
                details={"provider": self.name},
            )
        return distance_km, travel_time_minutes

    def _matrix_cache_key(
        self,
        origins: list[Place],
        destinations: list[Place],
        google_mode: str,
    ) -> str:
        origin_part = "|".join(self._place_cache_token(p) for p in origins)
        dest_part = "|".join(self._place_cache_token(p) for p in destinations)
        raw = f"v2|matrix|{google_mode}|{origin_part}|{dest_part}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"routes:google:matrix:{digest}"

    def _route_cache_key(
        self, origin: Place, destination: Place, google_mode: str
    ) -> str:
        raw = (
            f"v2|route|{google_mode}|"
            f"{self._place_cache_token(origin)}|{self._place_cache_token(destination)}"
        )
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"routes:google:route:{digest}"

    @staticmethod
    def _place_cache_token(place: Place) -> str:
        return (
            f"{place.id}:{round(float(place.latitude), 6)}:"
            f"{round(float(place.longitude), 6)}"
        )

    @staticmethod
    def _matrix_to_cache_payload(matrix: RouteMatrix) -> str:
        return json.dumps(
            {
                "place_ids": list(matrix.place_ids),
                "legs": [
                    {
                        "origin_place_id": leg.origin_place_id,
                        "destination_place_id": leg.destination_place_id,
                        "distance_km": leg.distance_km,
                        "travel_time_minutes": leg.travel_time_minutes,
                        "cost": leg.cost,
                        "travel_mode": leg.travel_mode.value,
                        "geometry": [list(p) for p in leg.geometry],
                        "geometry_source": leg.geometry_source,
                    }
                    for leg in matrix.legs
                ],
            }
        )

    @staticmethod
    def _matrix_from_cache_payload(payload: str, travel_mode: TravelMode) -> RouteMatrix:
        data = json.loads(payload)
        legs = [
            RouteLeg(
                origin_place_id=str(item["origin_place_id"]),
                destination_place_id=str(item["destination_place_id"]),
                distance_km=float(item["distance_km"]),
                travel_time_minutes=float(item["travel_time_minutes"]),
                cost=float(item.get("cost", 0.0)),
                travel_mode=TravelMode(item.get("travel_mode", travel_mode.value)),
                geometry=tuple(
                    (float(p[0]), float(p[1])) for p in item.get("geometry", [])
                ),
                geometry_source=str(
                    item.get("geometry_source", GeometrySource.NONE.value)
                ),
            )
            for item in data["legs"]
        ]
        return RouteMatrix(
            legs=tuple(legs),
            place_ids=tuple(str(pid) for pid in data["place_ids"]),
        )
