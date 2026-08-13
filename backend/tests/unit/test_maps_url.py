from __future__ import annotations

import pytest

from app.core.exceptions import ValidationAppError
from app.providers.places.maps_url import is_maps_url, parse_google_maps_url


def test_is_maps_url() -> None:
    assert is_maps_url("https://www.google.com/maps/place/Marina+Beach/@13.05,80.28,17z")
    assert not is_maps_url("Marina Beach")


def test_parse_coordinates_from_at() -> None:
    result = parse_google_maps_url(
        "https://www.google.com/maps/place/Marina+Beach/@13.0500,80.2824,17z"
    )
    assert result.has_coordinates
    assert result.latitude == pytest.approx(13.0500)
    assert result.longitude == pytest.approx(80.2824)
    assert result.place_name == "Marina Beach"


def test_parse_q_place_name() -> None:
    result = parse_google_maps_url("https://www.google.com/maps?q=Fort+St.+George+Chennai")
    assert result.place_name == "Fort St. George Chennai"


def test_unresolvable_maps_url() -> None:
    with pytest.raises(ValidationAppError) as exc:
        parse_google_maps_url("https://maps.app.goo.gl/abcdef")
    assert "safely resolve" in exc.value.message.lower() or "Could not" in exc.value.message
