from __future__ import annotations

from httpx import AsyncClient


async def test_resolve_location(client: AsyncClient) -> None:
    response = await client.post("/api/v1/locations/resolve", json={"query": "Chennai"})
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "Chennai"
    assert body["provider"] == "demo"
    assert body["latitude"] == 13.0827


async def test_resolve_location_empty(client: AsyncClient) -> None:
    response = await client.post("/api/v1/locations/resolve", json={"query": "   "})
    assert response.status_code == 422


async def test_resolve_location_not_found(client: AsyncClient) -> None:
    response = await client.post("/api/v1/locations/resolve", json={"query": "Narnia"})
    assert response.status_code == 404
    body = response.json()
    assert body["error"] == "not_found"


async def test_search_places(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/search",
        json={
            "location": {"latitude": 13.0827, "longitude": 80.2707},
            "query": "historical places",
            "radius": 15000,
            "limit": 10,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] > 0
    assert "id" in body["places"][0]
    assert "estimated_visit_duration_minutes" in body["places"][0]


async def test_search_places_invalid_radius(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/search",
        json={
            "location": {"latitude": 13.0827, "longitude": 80.2707},
            "radius": 0,
        },
    )
    assert response.status_code == 422


async def test_search_places_invalid_coordinates(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/search",
        json={
            "location": {"latitude": 200, "longitude": 80.2707},
            "radius": 5000,
        },
    )
    assert response.status_code == 422


async def test_resolve_place_must_visit(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/resolve",
        json={"query": "Marina Beach", "priority": "MUST_VISIT"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["place"]["name"] == "Marina Beach"
    assert body["priority"] == "MUST_VISIT"


async def test_resolve_place_nice_to_have(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/resolve",
        json={"query": "San Thome Basilica", "priority": "NICE_TO_HAVE"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["priority"] == "NICE_TO_HAVE"


async def test_resolve_place_not_found(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/resolve",
        json={"query": "Definitely Not A Real Place 12345"},
    )
    assert response.status_code == 404


async def test_resolve_place_from_maps_url_with_coords(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/resolve",
        json={
            "query": "https://www.google.com/maps/place/Marina+Beach/@13.0500,80.2824,17z",
            "priority": "MUST_VISIT",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["place"]["name"] == "Marina Beach"


async def test_unresolvable_maps_url(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/resolve",
        json={"query": "https://maps.app.goo.gl/shortlinkonly"},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
