# Algorithms

This project separates three problems:

| Problem | Phase | Algorithms |
|---|---|---|
| Shortest path A → B | 3–4 | Dijkstra, A* |
| Multi-stop ordering (visit set) | 5 | DP+Bitmask TSP, Nearest Neighbor, 2-opt |
| Which places to include | 6 | Interest match, weighted ranking, knapsack/greedy |
| Day/time assignment | 7 | Greedy day-pack + earliest feasible slot |

Do not confuse place **selection** with tour **ordering**, or either with
point-to-point **shortest paths**.

## Graph (Phase 3)

**Representation:** adjacency list · **Weights:** `DISTANCE` / `TRAVEL_TIME` / `COST`  
**Priority queue:** binary min-heap with lazy decrease-key.

## Dijkstra & A* (Phases 3–4)

Both return `ShortestPathResult` with path reconstruction, `nodes_explored`,
`execution_time_ms`, and `exploration_order`.

| | Dijkstra | A* |
|---|---|---|
| Heuristic | none | geographic / travel-time (COST → 0) |
| Optimal? | yes (non-negative weights) | yes if heuristic admissible |
| Complexity | O((V+E) log V) | O((V+E) log V) |

## Multi-stop / TSP (Phase 5)

Input: origin, required stops, optional destination, route matrix, weight,
`tour_type` (`OPEN` | `CLOSED`).

Algorithms consume only the **normalized route matrix** — never HTTP / providers.

Supports **asymmetric** directed costs (`cost(A,B) ≠ cost(B,A)`).

### TSP DP + Bitmask

**Module:** `app.algorithms.tsp.dp_bitmask`

State:

```text
dp[mask][i] = min cost to visit subset `mask` of intermediate stops, ending at i
```

Parent pointers recover the optimal sequence.

| | |
|---|---|
| Time | O(N² · 2^N) |
| Space | O(N · 2^N) |
| Optimal | **yes** (`optimal=true`) |

Handles N=0/1/2, open/closed tours, unreachable pairs (infeasible result).

### Nearest Neighbor

**Module:** `app.algorithms.heuristics.nearest_neighbor`

Greedy: from current place, pick the cheapest unvisited stop (ties → place id).

| | |
|---|---|
| Time | O(N²) |
| Space | O(N) |
| Optimal | **no** (`optimal=false`) |

Deterministic for a fixed matrix.

### 2-opt

**Module:** `app.algorithms.heuristics.two_opt`

Copies an initial route, reverses internal segments while cost improves.
Preserves origin, destination (open), and closed return. Never mutates input.

| | |
|---|---|
| Time | O(K · N²) for a straightforward pass strategy |
| Optimal | **no** — local search only |

Invariant: `final_cost <= initial_cost` (within `FLOAT_TOLERANCE`).

Returns `optimization_history` for Algorithm Insights visualization
(Phase 12; exposed when `include_trace=true` on compare APIs).

### Auto-selection

Configured via `TSP_BITMASK_MAX_N` (default 12):

```text
N <= threshold  →  DP_BITMASK
N >  threshold  →  NEAREST_NEIGHBOR_2OPT
```

Response includes `selection_reason`, e.g. `N=8 <= TSP_BITMASK_MAX_N=12`.

### Exact vs heuristic

- DP Bitmask → `optimal: true`
- Heuristics → `optimal: false`
- `optimality_verified: true` only when a heuristic cost matches a computed DP optimum

Cross-check property (tested): for the same problem, DP cost ≤ heuristic cost.

## Route providers

```text
RouteProvider
  ├── DemoRouteProvider
  └── GoogleRouteProvider
```

## Candidate selection (Phase 6)

**Modules:** `app.algorithms.selection.{interest,scoring,knapsack,selector}`  
**Feasibility:** `app.optimization.feasibility.FeasibilityEngine`  
**Orchestration:** `app.services.trip_planning_service.TripPlanningService`

### Interest matching

Deterministic category overlap (no LLM). User interests such as `HISTORY`,
`CULTURE`, `BEACH` map to place categories with an explainable score in
`[0, 1]`.

### Ranking

Configurable weighted score (interest, rating, popularity, proximity,
priority bonus, objective bonus, travel penalty). Weights come from Settings.

### Selection

```text
MUST VISIT → feasibility
          → rank NICE_TO_HAVE then DISCOVERED
          → top-N truncate
          → knapsack (small N) or greedy density
          → Phase 5 ordering
          → post-route travel feasibility + optional drops
```

| | Knapsack | Greedy |
|---|---|---|
| When | optional N ≤ `SELECTION_KNAPSACK_MAX_N` | larger N |
| Time | O(N · capacity) on visit-minute capacity | O(N log N) |
| Objective | maximize preference utility under capacity | approximate |

MUST VISIT is never silently removed. Optional exclusions carry
`ExclusionReasonCode` + human-readable reason metadata.

Cross-phase property (tested): selected places ⊆ input; route includes every
selected stop; every MUST VISIT appears; excluded optionals do not appear;
when DP is used, optimality flags remain valid.

## Multi-day scheduling (Phase 7)

**Modules:** `app.algorithms.scheduling.{opening_fit,scheduler,time_utils}`  
**Orchestration:** `app.services.itinerary_scheduling_service.ItinerarySchedulingService`

TSP does **not** understand opening hours. Scheduling consumes the Phase 5
ordered stop list and assigns day + clock time.

### Strategy

```text
Ordered route
  → greedy day packing (duration + travel capacity, not equal counts)
  → per-day earliest-feasible slot (opening hours + wait + avoided windows)
  → insert meals / breaks in gaps
  → validate daily travel / distance / boundaries
  → drop optional places on conflict; MUST → infeasible + relaxations
```

### Opening hours

A visit is valid only if `arrival ≥ opens` and `departure ≤ closes` for some
window that day. Multiple windows per day are supported. Waiting until opening
is recorded explicitly (`WAIT` timeline items).

### Complexity

Practical: **O(P · D · W · R)** where P = places, D = days, W = windows/day
(small), R = optional-drop retries (≤ P). Polynomial — not exponential TSP.

Optional benchmarks (`pytest -m benchmark`): 5 / 10 / 15 places.

## Weather / VisitScore (Phase 8)

**Modules:** `app.algorithms.weather.{suitability,visit_score,best_time,rescheduler}`  
**Providers:** `app.providers.weather`  
**Orchestration:** `WeatherAwareSchedulingService`

```text
Phase 7 itinerary + shared WeatherForecast
  → WeatherSuitability(place, weather)
  → VisitScore(place, time)
  → BestTimeEngine (opening-hours feasible slots)
  → optional reschedule if Δscore ≥ threshold
```

Weather never removes MUST VISIT or violates opening hours / avoided hours /
day boundaries. Missing weather → neutral scores + `weather.available=false`.

Complexity: O(P · T) scoring/best-time (P places, T candidate slots).

## Presentation (Phase 11+)

Interactive map and polished timeline are implemented as UI over planned
itineraries — they do not change algorithm results.
