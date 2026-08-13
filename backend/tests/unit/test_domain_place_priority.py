from __future__ import annotations

from app.domain.enums import PlacePriority
from app.domain.place import PlaceSelection
from app.providers.places.demo_data import DEMO_PLACES


def test_place_priority_values() -> None:
    assert PlacePriority.MUST_VISIT.value == "MUST_VISIT"
    assert PlacePriority.NICE_TO_HAVE.value == "NICE_TO_HAVE"
    assert PlacePriority.DISCOVERED.value == "DISCOVERED"


def test_place_selection_is_first_class_domain_object() -> None:
    place = DEMO_PLACES[0]
    selection = PlaceSelection(place=place, priority=PlacePriority.MUST_VISIT)
    assert selection.priority is PlacePriority.MUST_VISIT
    assert selection.place.id == place.id


def test_discovered_is_default_priority() -> None:
    assert DEMO_PLACES[0].default_priority is PlacePriority.DISCOVERED
