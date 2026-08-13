"""PlaceProvider interface.

Every place/location adapter -- Demo, Google, or a future replacement --
implements this Protocol and returns only normalized `app.domain` objects.
Nothing outside `app.providers` may depend on a provider-specific response
shape. This is what lets the (future) optimization engine consume
`list[Place]` without knowing where those places came from.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.geo import Coordinates
from app.domain.location import Location
from app.domain.place import Place


@runtime_checkable
class PlaceProvider(Protocol):
    """Provider-agnostic contract for place discovery and resolution."""

    @property
    def name(self) -> str:
        """Stable provider identifier (e.g. ``demo``, ``google``)."""
        ...

    async def resolve_location(self, query: str) -> Location:
        """Resolve a free-text destination (city/area) into a `Location`."""
        ...

    async def search_places(
        self,
        *,
        location: Coordinates,
        query: str | None = None,
        category: str | None = None,
        radius_meters: int = 5000,
        limit: int = 20,
    ) -> list[Place]:
        """Search for places near `location`, returning normalized `Place`s."""
        ...

    async def resolve_place(
        self,
        *,
        query: str | None = None,
        provider_place_id: str | None = None,
        coordinates: Coordinates | None = None,
        near: Coordinates | None = None,
    ) -> Place:
        """Resolve a user-entered place (name, id, or coordinates) to a `Place`."""
        ...

    async def get_place_details(self, provider_place_id: str) -> Place:
        """Fetch rich details for a previously known provider place id."""
        ...
