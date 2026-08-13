# Algorithm Architecture

How travel locations become an explainable multi-day itinerary.

```text
Travel Locations
       ↓
Weighted Graph
       │
       ├── Dijkstra
       │
       └── A*

Selected Attractions
       ↓
Multi-stop Optimization
       │
       ├── TSP DP (exact, small N)
       ├── Nearest Neighbor (fast construction)
       └── 2-opt (local improvement)

Selected Route
       ↓
Constraint Scheduler
       ↓
Weather / Best Time
       ↓
Final Itinerary
```

```mermaid
flowchart TD
  L[Travel locations] --> G[Weighted graph]
  G --> D[Dijkstra]
  G --> A[A*]
  S[Selected attractions] --> M[Multi-stop optimization]
  M --> DP[TSP DP Bitmask]
  M --> NN[Nearest Neighbor]
  M --> TO[2-opt]
  D --> R[Route segments]
  A --> R
  DP --> ORD[Ordered stops]
  NN --> ORD
  TO --> ORD
  ORD --> SCH[Constraint scheduler]
  SCH --> W[Weather / best time]
  W --> I[Final itinerary]
```

## Why each algorithm exists

| Algorithm | Why |
|---|---|
| **Dijkstra** | Exact shortest paths on non-negative travel graphs (distance / time / cost). |
| **A*** | Same optimality class with admissible heuristics — fewer nodes explored on spatial graphs. |
| **TSP DP** | Exact multi-stop ordering when `N ≤ TSP_BITMASK_MAX_N` (default 12). |
| **Nearest Neighbor** | Fast construction when exact TSP is too expensive. |
| **2-opt** | Local search that never worsens an NN route; improves large tours. |

## Complexity table

| Algorithm | Problem | Complexity | Optimal? | Scale |
|---|---|---|---|---|
| Dijkstra | Shortest path | O((V+E) log V) | Yes | Large |
| A* | Shortest path | O((V+E) log V) | Yes* | Large |
| TSP DP | Multi-stop | O(N² 2ᴺ) | Yes | Small N |
| Nearest Neighbor | Multi-stop | O(N²) | No | Large N |
| 2-opt | Route improvement | O(K N²) | No | Medium/Large |

> \* A* optimality depends on an admissible heuristic.

Exact DP is never executed above the configured threshold — including when a
client explicitly requests `DP_BITMASK` for oversized N (auto-downgrade to NN+2-opt).

See also [`algorithms.md`](algorithms.md) and [`algorithm-playground.md`](algorithm-playground.md).
