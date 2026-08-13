"""RouteProvider interface.

Returns normalized pairwise travel data. The graph builder and shortest-path
algorithms never see Google-specific (or demo-specific) response shapes.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.enums import TravelMode
from app.domain.place import Place
from app.domain.route import RouteMatrix


@runtime_checkable
class RouteProvider(Protocol):
    """Provider-agnostic contract for pairwise travel information."""

    @property
    def name(self) -> str:
        ...

    async def compute_route_matrix(
        self,
        origins: list[Place],
        destinations: list[Place],
        *,
        travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> RouteMatrix:
        """Return normalized origin×destination legs (no self-pairs required)."""
        ...

    async def build_matrix(
        self,
        places: list[Place],
        *,
        travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> RouteMatrix:
        """Return a deterministic pairwise matrix for the given places."""
        ...
