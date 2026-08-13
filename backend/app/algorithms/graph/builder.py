"""Build a WeightedGraph from normalized Places + a RouteMatrix.

This is pure graph construction -- no HTTP, no Dijkstra. The route matrix
may come from DemoRouteProvider or (later) GoogleRouteProvider; the builder
only consumes the normalized domain ``RouteMatrix``.
"""

from __future__ import annotations

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import GraphDirection, TravelMode
from app.core.exceptions import ValidationAppError
from app.domain.place import Place
from app.domain.route import RouteMatrix


def places_to_nodes(places: list[Place]) -> list[GraphNode]:
    """Convert domain Places into lightweight GraphNodes."""
    nodes: list[GraphNode] = []
    seen: set[str] = set()
    for place in places:
        node_id = str(place.id)
        if node_id in seen:
            continue
        seen.add(node_id)
        nodes.append(
            GraphNode(
                id=node_id,
                place_id=node_id,
                name=place.name,
                latitude=place.latitude,
                longitude=place.longitude,
            )
        )
    return nodes


def build_weighted_graph(
    places: list[Place],
    matrix: RouteMatrix,
    *,
    direction: GraphDirection = GraphDirection.DIRECTED,
) -> WeightedGraph:
    """Construct a weighted graph from places and pairwise route legs.

    Default ``direction=DIRECTED`` because a route matrix already contains
    both A→B and B→A legs (even when symmetric in demo mode). Using
    UNDIRECTED here would double-insert reverse edges.
    """
    if len(places) < 2:
        raise ValidationAppError(
            "At least two places are required to build a travel graph.",
            details={"place_count": len(places)},
        )

    graph = WeightedGraph(direction=direction)
    nodes = places_to_nodes(places)
    graph.add_nodes(nodes)

    node_ids = {node.id for node in nodes}
    for leg in matrix.legs:
        if leg.origin_place_id not in node_ids or leg.destination_place_id not in node_ids:
            continue
        # Map domain TravelMode to algorithm TravelMode (same StrEnum values)
        mode = TravelMode(leg.travel_mode.value)
        graph.add_edge(
            leg.origin_place_id,
            leg.destination_place_id,
            distance_km=leg.distance_km,
            travel_time_minutes=leg.travel_time_minutes,
            cost=leg.cost,
            travel_mode=mode,
        )

    if graph.edge_count() == 0:
        raise ValidationAppError(
            "Route matrix produced no edges for the given places.",
            details={"place_count": len(places), "matrix_legs": len(matrix.legs)},
        )

    return graph
