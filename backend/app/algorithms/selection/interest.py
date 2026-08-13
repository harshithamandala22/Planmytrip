"""Deterministic user-interest ↔ place-category matching (no LLM)."""

from __future__ import annotations

from collections.abc import Sequence

# Canonical interest tokens accepted by the planning API.
KNOWN_INTERESTS: frozenset[str] = frozenset(
    {
        "HISTORY",
        "BEACH",
        "FOOD",
        "CULTURE",
        "NATURE",
        "SHOPPING",
        "ART",
        "ARCHITECTURE",
        "ENTERTAINMENT",
        "MUSEUM",
        "TEMPLE",
        "PARK",
        "FAMILY",
        "RELIGION",
        "OUTDOORS",
        "INDOOR",
        "LANDMARK",
        "WALKING",
        "SCIENCE",
        "CAFE",
    }
)

# Map provider category tokens onto interest buckets.
_CATEGORY_ALIASES: dict[str, str] = {
    "history": "HISTORY",
    "historical": "HISTORY",
    "heritage": "HISTORY",
    "beach": "BEACH",
    "food": "FOOD",
    "cafe": "FOOD",
    "culture": "CULTURE",
    "cultural": "CULTURE",
    "nature": "NATURE",
    "park": "NATURE",
    "outdoors": "NATURE",
    "shopping": "SHOPPING",
    "art": "ART",
    "architecture": "ARCHITECTURE",
    "entertainment": "ENTERTAINMENT",
    "museum": "MUSEUM",
    "temple": "TEMPLE",
    "religion": "RELIGION",
    "family": "FAMILY",
    "indoor": "INDOOR",
    "landmark": "LANDMARK",
    "walking": "WALKING",
    "science": "SCIENCE",
}


def normalize_interest(token: str) -> str:
    cleaned = token.strip().upper().replace("-", "_").replace(" ", "_")
    return cleaned


def normalize_interests(interests: Sequence[str]) -> tuple[str, ...]:
    seen: list[str] = []
    for item in interests:
        norm = normalize_interest(item)
        if not norm:
            continue
        # Accept known interests or raw uppercase tokens from API.
        if norm not in seen:
            seen.append(norm)
    return tuple(seen)


def place_interest_tokens(categories: Sequence[str]) -> set[str]:
    tokens: set[str] = set()
    for category in categories:
        key = category.strip().lower()
        mapped = _CATEGORY_ALIASES.get(key)
        if mapped:
            tokens.add(mapped)
        tokens.add(normalize_interest(category))
    return tokens


def interest_match_score(
    user_interests: Sequence[str],
    place_categories: Sequence[str],
) -> float:
    """Return overlap score in [0, 1].

    score = |intersection| / |user_interests|
    When the user provides no interests, returns a neutral 0.5.
    """
    interests = normalize_interests(user_interests)
    if not interests:
        return 0.5
    place_tokens = place_interest_tokens(place_categories)
    hits = sum(1 for interest in interests if interest in place_tokens)
    return hits / len(interests)
