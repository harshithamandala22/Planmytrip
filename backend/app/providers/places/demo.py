"""Deterministic `DemoPlaceProvider`.

Works with zero external API keys. All lookups operate against the seeded
Chennai dataset in `demo_data.py`. Same inputs always yield the same outputs
— required for reproducible demos and tests.

Demo Mode currently simulates a Places API for **Chennai only**. Unsupported
cities return a clear NotFoundError (never silently substitute Chennai).
"""

from __future__ import annotations

from app.algorithms.selection.interest import normalize_interest, place_interest_tokens
from app.core.exceptions import NotFoundError, ValidationAppError
from app.domain.enums import LocationSource, ProviderName
from app.domain.geo import Coordinates, haversine_distance_km
from app.domain.location import Location, LocationCreate
from app.domain.place import Place
from app.providers.places.demo_data import (
    CHENNAI_ALIASES,
    DEMO_CITIES,
    DEMO_PLACES,
)

_DEMO_CITY_LIMITATION = (
    "Demo Mode currently contains Chennai sample data. "
    "Switch to a live PlaceProvider for other destinations."
)

# Interest / query synonyms beyond category aliases.
_QUERY_SYNONYMS: dict[str, frozenset[str]] = {
    "historical": frozenset({"history", "historical", "historic", "heritage", "museum"}),
    "historic": frozenset({"history", "historical", "historic", "heritage", "museum"}),
    "history": frozenset({"history", "historical", "historic", "heritage", "museum"}),
    "beaches": frozenset({"beach", "beaches", "outdoors", "coast"}),
    "beach": frozenset({"beach", "beaches", "outdoors", "coast"}),
    "food": frozenset({"food", "cafe", "dining", "restaurant", "restaurants"}),
    "dining": frozenset({"food", "cafe", "dining"}),
    "restaurant": frozenset({"food", "cafe", "dining"}),
    "restaurants": frozenset({"food", "cafe", "dining"}),
    "culture": frozenset({"culture", "cultural", "heritage", "temple", "art", "religion"}),
    "cultural": frozenset({"culture", "cultural", "heritage", "temple", "art"}),
    "temple": frozenset({"temple", "religion", "culture"}),
    "temples": frozenset({"temple", "religion", "culture"}),
    "museum": frozenset({"museum", "history", "indoor", "science"}),
    "museums": frozenset({"museum", "history", "indoor", "science"}),
    "park": frozenset({"park", "nature", "outdoors"}),
    "parks": frozenset({"park", "nature", "outdoors"}),
    "shopping": frozenset({"shopping", "mall", "market"}),
    "science": frozenset({"science", "museum", "planetarium"}),
}


class DemoPlaceProvider:
    """In-memory, seeded PlaceProvider implementation for DEMO_MODE."""

    def __init__(self) -> None:
        self._cities = list(DEMO_CITIES)
        self._places = list(DEMO_PLACES)
        self._places_by_id = {place.provider_place_id: place for place in self._places}

    @property
    def name(self) -> str:
        return ProviderName.DEMO.value

    async def resolve_location(self, query: str) -> Location:
        normalized = _normalize(query)
        if not normalized:
            raise ValidationAppError(
                "Location query must not be empty.",
                details={"field": "query"},
            )

        if normalized in CHENNAI_ALIASES or _looks_like_chennai(normalized):
            return self._cities[0]

        for city in self._cities:
            city_key = _normalize(city.name)
            if normalized == city_key or city_key in normalized:
                return city

        raise NotFoundError(
            f"No demo location matches '{query}'. {_DEMO_CITY_LIMITATION}",
            details={
                "query": query,
                "known_cities": [c.name for c in self._cities],
                "demo_limitation": "chennai_only",
                "hint": _DEMO_CITY_LIMITATION,
            },
        )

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

        # Reject searches clearly outside the Chennai demo footprint.
        chennai = self._cities[0]
        from_hub = haversine_distance_km(
            location,
            Coordinates(latitude=chennai.latitude, longitude=chennai.longitude),
        )
        if from_hub > 80.0:
            raise NotFoundError(
                f"Demo place search is only available near Chennai. {_DEMO_CITY_LIMITATION}",
                details={
                    "demo_limitation": "chennai_only",
                    "distance_from_chennai_km": round(from_hub, 2),
                    "hint": _DEMO_CITY_LIMITATION,
                },
            )

        query_tokens = _tokenize(query)
        category_key = _normalize(category) if category else None
        radius_km = radius_meters / 1000.0
        interest_hint = _interest_hint_from_tokens(query_tokens)

        scored: list[tuple[float, float, float, str, Place]] = []
        seen_ids: set[str] = set()
        for place in self._places:
            if place.provider_place_id in seen_ids:
                continue
            distance = haversine_distance_km(
                location,
                Coordinates(latitude=place.latitude, longitude=place.longitude),
            )
            if distance > radius_km:
                continue

            if category_key and not any(
                category_key in _normalize(c) for c in place.categories
            ):
                continue

            match_boost = 0.0
            if query_tokens:
                if not _matches_query(place, query_tokens):
                    continue
                match_boost = _query_relevance(place, query_tokens, interest_hint)

            seen_ids.add(place.provider_place_id)
            rating = place.rating if place.rating is not None else 0.0
            popularity = place.popularity if place.popularity is not None else 0.0
            # Deterministic: relevance, then rating, then closer, then name
            scored.append(
                (-match_boost, -rating, distance - popularity * 0.01, place.name.lower(), place)
            )

        scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return [item[4] for item in scored[:limit]]

    async def resolve_place(
        self,
        *,
        query: str | None = None,
        provider_place_id: str | None = None,
        coordinates: Coordinates | None = None,
        near: Coordinates | None = None,
    ) -> Place:
        if provider_place_id:
            place = self._places_by_id.get(provider_place_id)
            if place is None:
                raise NotFoundError(
                    f"No demo place with id '{provider_place_id}'.",
                    details={"provider_place_id": provider_place_id},
                )
            return place

        if coordinates is not None:
            return self._nearest(coordinates)

        if query:
            return self._resolve_by_name(query, near=near)

        raise ValidationAppError(
            "Provide query, provider_place_id, or coordinates to resolve a place.",
            details={"fields": ["query", "provider_place_id", "coordinates"]},
        )

    async def get_place_details(self, provider_place_id: str) -> Place:
        place = self._places_by_id.get(provider_place_id)
        if place is None:
            raise NotFoundError(
                f"No demo place with id '{provider_place_id}'.",
                details={"provider_place_id": provider_place_id},
            )
        return place

    def _resolve_by_name(self, query: str, *, near: Coordinates | None) -> Place:
        tokens = _tokenize(query)
        if not tokens:
            raise ValidationAppError(
                "Place query must not be empty.",
                details={"field": "query"},
            )

        candidates: list[tuple[int, float, Place]] = []
        for place in self._places:
            score = _name_match_score(place, tokens)
            if score <= 0:
                continue
            distance = 0.0
            if near is not None:
                distance = haversine_distance_km(
                    near,
                    Coordinates(latitude=place.latitude, longitude=place.longitude),
                )
            candidates.append((score, distance, place))

        if not candidates:
            raise NotFoundError(
                f"No demo place matches '{query}'.",
                details={"query": query},
            )

        candidates.sort(key=lambda item: (-item[0], item[1], item[2].name.lower()))
        return candidates[0][2]

    def _nearest(self, coordinates: Coordinates) -> Place:
        if not self._places:
            raise NotFoundError("Demo place catalog is empty.")

        ranked = sorted(
            self._places,
            key=lambda place: (
                haversine_distance_km(
                    coordinates,
                    Coordinates(latitude=place.latitude, longitude=place.longitude),
                ),
                place.name.lower(),
            ),
        )
        nearest = ranked[0]
        distance_km = haversine_distance_km(
            coordinates,
            Coordinates(latitude=nearest.latitude, longitude=nearest.longitude),
        )
        if distance_km > 2.0:
            raise NotFoundError(
                "Coordinates do not match any demo place closely enough.",
                details={
                    "latitude": coordinates.latitude,
                    "longitude": coordinates.longitude,
                    "nearest_place": nearest.name,
                    "distance_km": round(distance_km, 3),
                },
            )
        return nearest


def location_from_coordinates(
    *,
    latitude: float,
    longitude: float,
    name: str | None = None,
) -> Location:
    """Build a synthetic Location for coordinate-only / Maps-URL inputs."""
    return LocationCreate(
        name=name or f"Location ({latitude:.5f}, {longitude:.5f})",
        latitude=latitude,
        longitude=longitude,
        address=None,
        provider=ProviderName.DEMO,
        provider_place_id=f"demo:coords:{latitude:.5f},{longitude:.5f}",
        source=LocationSource.COORDINATES,
    ).to_location()


def _normalize(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.strip().lower().replace(",", " ").split())


def _looks_like_chennai(normalized: str) -> bool:
    return "chennai" in normalized or "madras" in normalized


def _tokenize(value: str | None) -> list[str]:
    normalized = _normalize(value)
    if not normalized:
        return []
    stop = {
        "the",
        "a",
        "an",
        "in",
        "of",
        "and",
        "to",
        "for",
        "places",
        "place",
        "i",
        "like",
        "love",
        "want",
        "with",
    }
    return [token for token in normalized.split() if token not in stop]


def _interest_hint_from_tokens(tokens: list[str]) -> set[str]:
    """Map free-text tokens onto canonical interest labels via synonyms."""
    hints: set[str] = set()
    for token in tokens:
        hints.add(normalize_interest(token))
        syn = _QUERY_SYNONYMS.get(token, frozenset({token}))
        # Reuse place_interest_tokens on synonym "categories"
        hints.update(place_interest_tokens(list(syn)))
    return {h for h in hints if h}


def _matches_query(place: Place, tokens: list[str]) -> bool:
    haystack = " ".join(
        [
            place.name,
            place.address or "",
            " ".join(place.categories),
            " ".join(place.metadata.values()),
        ]
    ).lower()
    expanded: set[str] = set()
    for token in tokens:
        expanded.add(token)
        expanded.update(_QUERY_SYNONYMS.get(token, frozenset()))
        expanded.add(normalize_interest(token).lower())
    return any(token in haystack for token in expanded)


def _query_relevance(
    place: Place, tokens: list[str], interest_hint: set[str]
) -> float:
    score = 0.0
    name = _normalize(place.name)
    for token in tokens:
        if token in name:
            score += 2.0
        elif any(token in _normalize(c) for c in place.categories):
            score += 1.2
    if interest_hint:
        place_tokens = place_interest_tokens(place.categories)
        overlap = len(interest_hint.intersection(place_tokens))
        score += overlap * 1.5
    return score


def _name_match_score(place: Place, tokens: list[str]) -> int:
    name = _normalize(place.name)
    address = _normalize(place.address)
    score = 0
    joined = " ".join(tokens)
    if joined == name:
        score += 100
    elif joined in name:
        score += 60
    elif name in joined:
        score += 50
    for token in tokens:
        if token in name:
            score += 10
        elif token in address:
            score += 4
        elif any(token in _normalize(c) for c in place.categories):
            score += 2
    return score
