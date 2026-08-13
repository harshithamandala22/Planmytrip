"""Expanded DemoPlaceProvider catalog + discovery behaviour."""

from __future__ import annotations

import pytest

from app.core.exceptions import NotFoundError, ValidationAppError
from app.domain.enums import IndoorOutdoor
from app.domain.geo import Coordinates
from app.providers.places.demo import DemoPlaceProvider
from app.providers.places.demo_data import CHENNAI, DEMO_PLACES
from app.providers.routes.demo import DemoRouteProvider


@pytest.fixture
def provider() -> DemoPlaceProvider:
    return DemoPlaceProvider()


async def test_resolve_location_chennai(provider: DemoPlaceProvider) -> None:
    location = await provider.resolve_location("Chennai")
    assert location.name == "Chennai"
    assert location.latitude == CHENNAI.latitude


@pytest.mark.parametrize(
    "query",
    ["Madras", "Chennai city", "Chennai, Tamil Nadu", "chennai india"],
)
async def test_resolve_location_chennai_aliases(
    provider: DemoPlaceProvider, query: str
) -> None:
    location = await provider.resolve_location(query)
    assert location.name == "Chennai"


async def test_unsupported_destination_clear_message(
    provider: DemoPlaceProvider,
) -> None:
    with pytest.raises(NotFoundError) as exc:
        await provider.resolve_location("Hyderabad")
    assert "Chennai sample data" in exc.value.message
    assert exc.value.details.get("demo_limitation") == "chennai_only"


async def test_search_is_deterministic(provider: DemoPlaceProvider) -> None:
    coords = Coordinates(latitude=CHENNAI.latitude, longitude=CHENNAI.longitude)
    first = await provider.search_places(
        location=coords, query="history", radius_meters=25000, limit=10
    )
    second = await provider.search_places(
        location=coords, query="history", radius_meters=25000, limit=10
    )
    assert [p.id for p in first] == [p.id for p in second]
    assert len(first) > 0


async def test_search_no_duplicates(provider: DemoPlaceProvider) -> None:
    coords = Coordinates(latitude=CHENNAI.latitude, longitude=CHENNAI.longitude)
    places = await provider.search_places(
        location=coords, query=None, radius_meters=40000, limit=50
    )
    ids = [p.provider_place_id for p in places]
    assert len(ids) == len(set(ids))


async def test_history_interest_prioritizes_historical(
    provider: DemoPlaceProvider,
) -> None:
    coords = Coordinates(latitude=CHENNAI.latitude, longitude=CHENNAI.longitude)
    places = await provider.search_places(
        location=coords, query="history", radius_meters=25000, limit=8
    )
    assert places
    top_names = {p.name for p in places[:5]}
    assert top_names & {
        "Fort St. George",
        "Government Museum",
        "Vivekananda House",
        "San Thome Basilica",
        "Fort Museum",
        "Ripon Building",
    }


async def test_beach_interest_prioritizes_beaches(provider: DemoPlaceProvider) -> None:
    coords = Coordinates(latitude=CHENNAI.latitude, longitude=CHENNAI.longitude)
    places = await provider.search_places(
        location=coords, query="beaches", radius_meters=25000, limit=8
    )
    assert places
    assert any("beach" in p.categories for p in places[:3])


async def test_mixed_interests_return_mixed_set(provider: DemoPlaceProvider) -> None:
    coords = Coordinates(latitude=CHENNAI.latitude, longitude=CHENNAI.longitude)
    history = await provider.search_places(
        location=coords, query="history", radius_meters=30000, limit=10
    )
    food = await provider.search_places(
        location=coords, query="food", radius_meters=30000, limit=10
    )
    beaches = await provider.search_places(
        location=coords, query="beaches", radius_meters=30000, limit=10
    )
    assert history and food and beaches
    assert {p.provider_place_id for p in history} != {
        p.provider_place_id for p in beaches
    }


async def test_search_category_filter(provider: DemoPlaceProvider) -> None:
    coords = Coordinates(latitude=CHENNAI.latitude, longitude=CHENNAI.longitude)
    beaches = await provider.search_places(
        location=coords, category="beach", radius_meters=30000, limit=20
    )
    assert beaches
    assert all("beach" in p.categories for p in beaches)


async def test_resolve_place_by_name(provider: DemoPlaceProvider) -> None:
    place = await provider.resolve_place(query="Marina Beach")
    assert place.name == "Marina Beach"
    assert place.provider_place_id == "demo:chennai:marina-beach"


async def test_resolve_must_and_nice_places(provider: DemoPlaceProvider) -> None:
    marina = await provider.resolve_place(query="Marina Beach")
    fort = await provider.resolve_place(query="Fort St. George")
    museum = await provider.resolve_place(query="Government Museum")
    assert marina.provider_place_id.startswith("demo:chennai:")
    assert fort.provider_place_id.startswith("demo:chennai:")
    assert museum.provider_place_id.startswith("demo:chennai:")


async def test_resolve_place_by_id(provider: DemoPlaceProvider) -> None:
    expected = next(p for p in DEMO_PLACES if "marina-beach" in p.provider_place_id)
    place = await provider.resolve_place(provider_place_id=expected.provider_place_id)
    assert place.id == expected.id


async def test_resolve_place_not_found(provider: DemoPlaceProvider) -> None:
    with pytest.raises(NotFoundError):
        await provider.resolve_place(query="Completely Unknown Attraction XYZ")


async def test_get_place_details(provider: DemoPlaceProvider) -> None:
    details = await provider.get_place_details("demo:chennai:fort-st-george")
    assert details.name == "Fort St. George"
    assert details.opening_hours is not None


async def test_invalid_radius(provider: DemoPlaceProvider) -> None:
    with pytest.raises(ValidationAppError):
        await provider.search_places(
            location=Coordinates(latitude=13.0, longitude=80.0),
            radius_meters=0,
        )


async def test_expanded_catalog_quality() -> None:
    assert 40 <= len(DEMO_PLACES) <= 60
    durations = {p.estimated_visit_duration_minutes for p in DEMO_PLACES}
    assert len(durations) >= 5
    assert all(p.estimated_visit_duration_minutes for p in DEMO_PLACES)
    assert all(-90 <= p.latitude <= 90 and -180 <= p.longitude <= 180 for p in DEMO_PLACES)
    assert all(p.opening_hours is not None for p in DEMO_PLACES)
    assert any(p.indoor_outdoor is IndoorOutdoor.INDOOR for p in DEMO_PLACES)
    assert any(p.indoor_outdoor is IndoorOutdoor.OUTDOOR for p in DEMO_PLACES)
    assert any(p.indoor_outdoor is IndoorOutdoor.MIXED for p in DEMO_PLACES)
    assert any(p.opening_hours and p.opening_hours.is_24_hours for p in DEMO_PLACES)
    assert any(
        p.opening_hours and not p.opening_hours.is_24_hours for p in DEMO_PLACES
    )
    # Geographic spread across Chennai metro
    lats = [p.latitude for p in DEMO_PLACES]
    lons = [p.longitude for p in DEMO_PLACES]
    assert max(lats) - min(lats) > 0.2
    assert max(lons) - min(lons) > 0.05


async def test_demo_route_matrix_on_expanded_catalog() -> None:
    sample = list(DEMO_PLACES[:12])
    routes = DemoRouteProvider()
    matrix = await routes.compute_route_matrix(sample, sample)
    assert len(matrix.place_ids) == 12
    assert len(matrix.legs) == 12 * 11
    assert all(leg.distance_km > 0 for leg in matrix.legs)


async def test_search_far_from_chennai_rejected(provider: DemoPlaceProvider) -> None:
    with pytest.raises(NotFoundError) as exc:
        await provider.search_places(
            location=Coordinates(latitude=17.3850, longitude=78.4867),  # Hyderabad
            query="history",
            radius_meters=10000,
        )
    assert "Chennai" in exc.value.message
