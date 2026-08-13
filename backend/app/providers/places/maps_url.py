"""Safe Google Maps URL parsing.

Does NOT scrape Google Maps HTML. Only extracts information that is
directly present in the URL (coordinates, place_id query params, or
`q=` place-name queries). When reliable resolution is not possible,
callers receive a structured validation error asking the user to confirm
the place by name, address, or map selection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qs, unquote, urlparse

from app.core.exceptions import ValidationAppError

# @lat,lng or @lat,lng,zoom
_AT_COORD_RE = re.compile(
    r"@(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)(?:,\d+(?:\.\d+)?)?",
)
# !3dLAT!4dLNG (common in Google Maps place deep links)
_BANG_COORD_RE = re.compile(r"!3d(-?\d+(?:\.\d+)?)!4d(-?\d+(?:\.\d+)?)")
# q=lat,lng
_Q_COORD_RE = re.compile(r"^(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class MapsUrlResolution:
    """Best-effort parse result for a Maps URL."""

    latitude: float | None = None
    longitude: float | None = None
    place_name: str | None = None
    provider_place_id: str | None = None
    raw_url: str = ""

    @property
    def has_coordinates(self) -> bool:
        return self.latitude is not None and self.longitude is not None

    @property
    def is_resolvable(self) -> bool:
        return (
            self.has_coordinates
            or bool(self.provider_place_id)
            or bool(self.place_name and self.place_name.strip())
        )


def is_maps_url(value: str) -> bool:
    lowered = value.strip().lower()
    return any(
        token in lowered
        for token in (
            "google.com/maps",
            "maps.google.",
            "goo.gl/maps",
            "maps.app.goo.gl",
        )
    )


def parse_google_maps_url(url: str) -> MapsUrlResolution:
    """Extract resolvable identifiers from a Google Maps URL.

    Raises `ValidationAppError` when the URL is recognizably a Maps link but
    contains nothing we can safely resolve without scraping.
    """
    stripped = url.strip()
    if not stripped:
        raise ValidationAppError("Maps URL must not be empty.", details={"field": "query"})

    if not is_maps_url(stripped):
        raise ValidationAppError(
            "URL does not look like a Google Maps link.",
            details={"field": "query", "url": stripped},
        )

    parsed = urlparse(stripped)
    query = parse_qs(parsed.query)

    latitude: float | None = None
    longitude: float | None = None
    place_name: str | None = None
    provider_place_id: str | None = None

    # place_id query param (rarely present, but safe when it is)
    if "query_place_id" in query:
        provider_place_id = query["query_place_id"][0]
    elif "place_id" in query:
        provider_place_id = query["place_id"][0]

    # q= may be coordinates or a place name
    if "q" in query:
        q_value = unquote(query["q"][0]).strip()
        coord_match = _Q_COORD_RE.match(q_value)
        if coord_match:
            latitude = float(coord_match.group(1))
            longitude = float(coord_match.group(2))
        elif q_value:
            place_name = q_value

    path_and_fragment = f"{parsed.path}?{parsed.query}#{parsed.fragment}"

    if latitude is None:
        at_match = _AT_COORD_RE.search(path_and_fragment)
        if at_match:
            latitude = float(at_match.group(1))
            longitude = float(at_match.group(2))

    if latitude is None:
        bang_match = _BANG_COORD_RE.search(path_and_fragment)
        if bang_match:
            latitude = float(bang_match.group(1))
            longitude = float(bang_match.group(2))

    # /place/Place+Name/ pattern
    if place_name is None:
        place_match = re.search(r"/place/([^/]+)", parsed.path)
        if place_match:
            place_name = unquote(place_match.group(1)).replace("+", " ").strip()

    result = MapsUrlResolution(
        latitude=latitude,
        longitude=longitude,
        place_name=place_name,
        provider_place_id=provider_place_id,
        raw_url=stripped,
    )

    if not result.is_resolvable:
        raise ValidationAppError(
            "Could not safely resolve this Google Maps URL. "
            "Provide a place name, address, coordinates, or select the "
            "location on the map instead. HTML scraping is not supported.",
            details={
                "field": "query",
                "url": stripped,
                "hint": "Use a URL that includes @lat,lng or a /place/Name path, "
                "or enter the place name directly.",
            },
        )

    if result.has_coordinates:
        assert result.latitude is not None and result.longitude is not None
        if not (-90 <= result.latitude <= 90 and -180 <= result.longitude <= 180):
            raise ValidationAppError(
                "Maps URL contains invalid coordinates.",
                details={
                    "latitude": result.latitude,
                    "longitude": result.longitude,
                },
            )

    return result
