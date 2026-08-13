"""Algorithm Insights / playground DTOs (Phase 12)."""

from __future__ import annotations

from pydantic import BaseModel

from app.config import Settings, get_settings


class AlgorithmCatalogCard(BaseModel):
    id: str
    name: str
    purpose: str
    guarantee: str
    complexity: str
    use_case: str
    problem: str
    optimal: bool | None = None  # None = conditional (A*)


class DpGrowthRow(BaseModel):
    n: int
    table_cells: int
    note: str = "table_cells = n · 2^n for intermediate-stop DP table"


class AlgorithmCatalogResponse(BaseModel):
    algorithms: list[AlgorithmCatalogCard]
    tsp_bitmask_max_n: int
    two_opt_max_iterations: int
    dp_growth: list[DpGrowthRow]
    why_multiple: str

    @classmethod
    def build(cls, settings: Settings | None = None) -> AlgorithmCatalogResponse:
        s = settings or get_settings()
        threshold = s.tsp_bitmask_max_n
        growth = [
            DpGrowthRow(n=n, table_cells=n * (1 << n))
            for n in (4, 6, 8, 10, 12)
            if n <= max(threshold, 12)
        ]
        return cls(
            algorithms=[
                AlgorithmCatalogCard(
                    id="DIJKSTRA",
                    name="Dijkstra",
                    purpose="Shortest path",
                    guarantee="Optimal",
                    complexity="O((V + E) log V)",
                    use_case="Non-negative weighted graphs",
                    problem="Shortest Path",
                    optimal=True,
                ),
                AlgorithmCatalogCard(
                    id="ASTAR",
                    name="A*",
                    purpose="Shortest path",
                    guarantee="Optimal when heuristic is admissible",
                    complexity="O((V + E) log V)",
                    use_case="Spatial graphs with a useful heuristic",
                    problem="Shortest Path",
                    optimal=None,
                ),
                AlgorithmCatalogCard(
                    id="DP_BITMASK",
                    name="TSP DP / Bitmask",
                    purpose="Exact multi-stop ordering",
                    guarantee="Optimal",
                    complexity="O(N² 2^N)",
                    use_case="Small number of stops",
                    problem="Multi-stop",
                    optimal=True,
                ),
                AlgorithmCatalogCard(
                    id="NEAREST_NEIGHBOR",
                    name="Nearest Neighbor",
                    purpose="Fast route construction",
                    guarantee="Not optimal",
                    complexity="O(N²)",
                    use_case="Large candidate sets",
                    problem="Multi-stop",
                    optimal=False,
                ),
                AlgorithmCatalogCard(
                    id="NEAREST_NEIGHBOR_2OPT",
                    name="2-opt",
                    purpose="Improve an existing route",
                    guarantee="Local improvement",
                    complexity="O(K N²)",
                    use_case="Improve heuristic routes",
                    problem="Route Improvement",
                    optimal=False,
                ),
            ],
            tsp_bitmask_max_n=threshold,
            two_opt_max_iterations=s.two_opt_max_iterations,
            dp_growth=growth,
            why_multiple=(
                "No single algorithm is ideal for every trip. "
                "Small trips can use exact dynamic programming. "
                "Large trips need scalable heuristics. "
                "Spatial shortest-path problems benefit from A*."
            ),
        )

