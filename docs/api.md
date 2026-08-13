# API Documentation

Base prefix: `/api/v1`

Error shape (application errors):

```json
{
  "error": "not_found",
  "message": "human-readable explanation",
  "details": {}
}
```

## System

### `GET /health` (unversioned)

Liveness probe for orchestrators.

### `GET /api/v1/health`

Application + dependency status (`database`, `cache`, `demo_mode`).

---

## Locations

### `POST /api/v1/locations/resolve`

Resolve a destination (city/area name or safely-parsable Maps URL).

Request:

```json
{ "query": "Chennai" }
```

Response:

```json
{
  "id": "...",
  "name": "Chennai",
  "latitude": 13.0827,
  "longitude": 80.2707,
  "address": "Chennai, Tamil Nadu, India",
  "provider": "demo",
  "provider_place_id": "demo:city:chennai",
  "source": "SEARCH"
}
```

---

## Places

### `POST /api/v1/places/search`

Search near a coordinate.

Request:

```json
{
  "location": { "latitude": 13.0827, "longitude": 80.2707 },
  "query": "historical places",
  "radius": 10000,
  "limit": 20
}
```

Response: `{ "count": N, "places": [ PlaceResponse, ... ] }`

Each place includes coordinates, categories, rating, visit duration, indoor/outdoor, opening hours, accessibility, and `default_priority` (`DISCOVERED` for provider results).

### `POST /api/v1/places/resolve`

Resolve a user-entered place and optionally attach priority.

Request:

```json
{
  "query": "Marina Beach",
  "priority": "MUST_VISIT"
}
```

Also accepts `provider_place_id`, coordinates, `near`, or a Google Maps URL in `query`.

Response:

```json
{
  "place": { "...": "PlaceResponse" },
  "priority": "MUST_VISIT"
}
```

Priority values: `MUST_VISIT` | `NICE_TO_HAVE` | `DISCOVERED`.

---

## Route / Graph

### `POST /api/v1/route/shortest-path`

Run Dijkstra or A* on a travel graph built from the given places.

Request:

```json
{
  "origin": "demo:chennai:kapaleeshwarar-temple",
  "destination": "demo:chennai:marina-beach",
  "weight": "TRAVEL_TIME",
  "algorithm": "ASTAR",
  "place_ids": [
    "demo:chennai:kapaleeshwarar-temple",
    "demo:chennai:san-thome-basilica",
    "demo:chennai:marina-beach"
  ]
}
```

- `weight`: `DISTANCE` | `TRAVEL_TIME` | `COST`
- `algorithm`: `DIJKSTRA` | `ASTAR` (optional; defaults to `DIJKSTRA`)

Response includes `path` / `path_names`, totals, `nodes_explored`, measured
`execution_time_ms`, and `exploration_order` (for future visualization).

In `DEMO_MODE=true`, distances/times are synthetic (haversine-based). With
`DEMO_MODE=false`, they come from Google Routes (server-side key only).

### `POST /api/v1/route/graph`

Build a weighted graph and return metadata:

```json
{ "nodes": 3, "edges": 6, "directed": true, "direction": "DIRECTED", "place_ids": [] }
```

### `POST /api/v1/route/optimize`

Multi-stop tour ordering (TSP / heuristics). Distinct from shortest-path.

Request:

```json
{
  "origin": "place-1",
  "stops": ["place-2", "place-3", "place-4"],
  "destination": "place-5",
  "weight": "TRAVEL_TIME",
  "algorithm": "AUTO",
  "tour_type": "OPEN"
}
```

- `algorithm`: `AUTO` | `DP_BITMASK` | `NEAREST_NEIGHBOR` | `NEAREST_NEIGHBOR_2OPT`
- `tour_type`: `OPEN` | `CLOSED`
- `AUTO` selects DP when `N <= TSP_BITMASK_MAX_N`, else NN+2-opt, and returns
  `selection_reason`.

Response includes ordered `route` / `route_names`, totals, `optimal`,
`dp_states` / `iterations` / `improvement_percent` / `optimization_history`
when applicable. Infeasible tours return `feasible: false` with a reason
(stops are never silently dropped).

---

## Errors

Application errors use a consistent JSON shape:

```json
{
  "error": "infeasible_plan",
  "message": "…",
  "details": {}
}
```

| Status | Typical `error` | Meaning |
|---|---|---|
| 422 | `validation_error` | Request schema / field validation |
| 404 | `not_found` | Missing resource |
| 409 | `infeasible_plan` | Constraints cannot be satisfied |
| 429 | `rate_limited` | Upstream provider quota / rate limit |
| 503 | `provider_unavailable` | Upstream timeout / outage / missing key |
| 500 | `internal_error` | Unexpected failure (no stack traces) |

Responses include `X-Request-ID` (accepted from the client when valid, otherwise generated).

Health:

| Path | Role |
|---|---|
| `/health` / `/health/live` | Liveness (no dependency checks) |
| `/health/ready` | Readiness — **503** if database unreachable |
| `/api/v1/health` | Detailed status (`ok` / `degraded`) |

## Algorithms

### `GET /api/v1/algorithms/catalog`

Static educational catalog for Algorithm Insights (Phase 12): algorithm cards
(purpose, guarantee, complexity, use), configured `TSP_BITMASK_MAX_N` /
`TWO_OPT_MAX_ITERATIONS`, and a small DP-state growth table for N=4…12.

Does not run algorithms.

### `POST /api/v1/algorithms/compare`

Run Dijkstra and A* on the same prepared graph / problem.

Request:

```json
{
  "origin": "demo:chennai:kapaleeshwarar-temple",
  "destination": "demo:chennai:marina-beach",
  "weight": "TRAVEL_TIME",
  "place_ids": [
    "demo:chennai:kapaleeshwarar-temple",
    "demo:chennai:marina-beach",
    "demo:chennai:fort-st-george"
  ],
  "include_trace": false
}
```

`include_trace` defaults to **false**. When `true`, responses include
`exploration_order` for step-through visualization. Production callers should
leave it false.

Response shape:

```json
{
  "problem": {
    "origin": "...",
    "destination": "...",
    "weight": "TRAVEL_TIME"
  },
  "graph": {
    "nodes": 12,
    "edges": 66,
    "graph_type": "Directed",
    "weight": "TRAVEL_TIME",
    "travel_mode": "DRIVING"
  },
  "places": [
    { "id": "...", "name": "...", "lat": 13.03, "lng": 80.27 }
  ],
  "results": [
    {
      "algorithm": "DIJKSTRA",
      "total_weight": 21.4,
      "nodes_explored": 15,
      "edges_relaxed": 40,
      "execution_time_ms": 0.31,
      "optimal": true,
      "path": [],
      "exploration_order": []
    },
    {
      "algorithm": "ASTAR",
      "total_weight": 21.4,
      "nodes_explored": 8,
      "execution_time_ms": 0.18,
      "optimal": true,
      "path": [],
      "exploration_order": []
    }
  ],
  "comparison": {
    "same_optimal_cost": true,
    "nodes_explored_difference": 7,
    "astar_nodes_reduction_percent": 46.7
  },
  "include_trace": false
}
```

Metrics are measured from real algorithm runs — never fabricated.

### `POST /api/v1/algorithms/compare-multi-stop`

Compare DP Bitmask, Nearest Neighbor, and Nearest Neighbor + 2-opt on one
multi-stop problem. DP is skipped (with an explicit reason) when
`N > TSP_BITMASK_MAX_N`.

Request:

```json
{
  "origin": "place-1",
  "stops": ["place-2", "place-3", "place-4", "place-5"],
  "destination": "place-6",
  "weight": "DISTANCE",
  "tour_type": "OPEN",
  "include_trace": false
}
```

Response includes per-algorithm route, distance, travel time, cost, execution
time, optimality flags, 2-opt improvement, and any skipped-algorithm reasons.
With `include_trace=true`, NN includes `construction_steps` and metadata
(e.g. `optimization_history` for 2-opt). Also returns AUTO `selection`
preview (`selected_algorithm`, `selection_reason`, `n`, `threshold`).

---

## Trips (Phase 6)

### `POST /api/v1/trips/plan`

Select attractions under constraints, then optimize visit order via Phase 5.

Request:

```json
{
  "origin": "place-1",
  "must_visit": ["place-2", "place-3"],
  "nice_to_have": ["place-4", "place-5"],
  "discovered": ["place-6", "place-7"],
  "constraints": {
    "max_budget": 5000,
    "max_attractions": 6,
    "min_attractions": 2,
    "max_visit_duration_minutes": 480,
    "max_total_travel_time_minutes": 180,
    "max_total_distance_km": 80
  },
  "objective": "BALANCED",
  "interests": ["HISTORY", "CULTURE"],
  "tour_type": "OPEN",
  "algorithm": "AUTO",
  "discover_additional": false
}
```

Objectives: `BALANCED` | `MINIMUM_TRAVEL` | `MAXIMUM_EXPERIENCES` |
`BUDGET_FRIENDLY` | `RELAXED`.

Response (shape):

```json
{
  "feasible": true,
  "objective": "BALANCED",
  "selected_places": [
    {
      "place_id": "...",
      "place_name": "...",
      "priority": "MUST_VISIT",
      "score": 0,
      "estimated_cost": 200,
      "visit_duration_minutes": 90
    }
  ],
  "excluded_places": [
    {
      "place_id": "...",
      "place_name": "...",
      "priority": "NICE_TO_HAVE",
      "reason_code": "MAX_ATTRACTIONS",
      "reason": "...",
      "score": 0.72
    }
  ],
  "route": {},
  "constraints": {
    "budget": { "limit": 5000, "used": 4300 },
    "attractions": { "limit": 6, "used": 4 }
  },
  "violations": [],
  "selection_metadata": {},
  "optimization_metadata": {},
  "relaxation_suggestions": [],
  "message": null
}
```

If the MUST VISIT set alone is infeasible, the API returns **409** with
structured violations and relaxation suggestions — MUST places are never
silently dropped.

### `POST /api/v1/trips/schedule`

Runs Phase 6 selection + Phase 5 ordering + Phase 7 multi-day scheduling
(trips are request-only; no persistent `trip_id` yet).

Request (abridged):

```json
{
  "origin": "place-1",
  "must_visit": ["place-2"],
  "nice_to_have": ["place-3"],
  "discovered": ["place-4"],
  "start_date": "2026-08-15",
  "end_date": "2026-08-17",
  "day_start": "09:00",
  "day_end": "20:00",
  "meal_duration_minutes": { "breakfast": 30, "lunch": 60, "dinner": 60 },
  "break_duration_minutes": 20,
  "preferred_hours": ["10:00-12:00"],
  "avoided_hours": ["12:00-16:00"],
  "max_daily_travel_time_minutes": 180,
  "max_attractions_per_day": 4,
  "objective": "BALANCED"
}
```

Response includes `plan` (Phase 6/5), `days` with `timeline` items
(`STOP` / `TRAVEL` / `WAIT` / `MEAL` / `BREAK`), `summary`, `unscheduled`,
`violations`, `relaxations`, and `scheduling_metadata`.

MUST VISIT scheduling conflicts (e.g. closed all trip days) return **409**.

---

## Weather (Phase 8)

### `GET /api/v1/weather`

Query: `latitude`, `longitude`, `start_date`, optional `end_date`.

Returns normalized hourly + daily forecast (`provider`, `is_demo`,
`retrieved_at`). In `DEMO_MODE` this never requires `WEATHER_API_KEY`.

### `POST /api/v1/trips/weather-aware-schedule`

Same body as `/trips/schedule`. Response wraps the Phase 7 schedule plus:

- `weather` status (`available`, `provider`, `reason`, `is_demo`)
- `weather_days` (daily suitability + per-stop weather / VisitScore / reasons)
- `best_times` (recommended / alternative / avoid windows)
- `reschedule_count`
- `map` (Phase 11) — markers, route segments with geometry, bounds, demo flags
- `explanation` (optional, Phase 10) when `include_explanation: true`

If weather fails, `weather.available=false` and the Phase 7 schedule is still
returned — never invented weather.

### Map payload (Phase 11)

Attached on weather-aware schedule responses (no extra N+1 route calls):

```json
{
  "map": {
    "markers": [
      {
        "place_id": "...",
        "place_name": "Marina Beach",
        "latitude": 13.05,
        "longitude": 80.28,
        "day": 1,
        "sequence": 1,
        "priority": "MUST_VISIT",
        "scheduled_start": "2026-08-15T17:00",
        "scheduled_end": "2026-08-15T18:30",
        "visit_duration_minutes": 90,
        "weather_suitability": 0.8,
        "outdoor_suitability_label": "GOOD"
      }
    ],
    "segments": [
      {
        "day": 1,
        "sequence": 1,
        "from_place_id": "...",
        "to_place_id": "...",
        "distance_km": 4.2,
        "duration_minutes": 18,
        "travel_mode": "DRIVING",
        "geometry": [[13.05, 80.25], [13.06, 80.26]],
        "geometry_source": "DEMO_SYNTHETIC"
      }
    ],
    "days": [1, 2],
    "bounds": [13.03, 80.25, 13.08, 80.29],
    "geometry_available": true,
    "is_demo_geometry": true
  }
}
```

`geometry_source` is `PROVIDER` | `DEMO_SYNTHETIC` | `NONE`. Frontend must
render these values; it must not invent road geometry.

---

## Constraints / NL preferences (Phase 9)

### `POST /api/v1/constraints/parse`

Request:

```json
{ "text": "I want a relaxed trip with low walking..." }
```

Response:

```json
{
  "preferences": { "interests": ["HISTORY"], "walking_tolerance": "LOW" },
  "constraints": { "avoided_hours": ["12:00-16:00"], "objective": "RELAXED" },
  "llm_available": true,
  "model": "demo-llm-v1",
  "provider": "demo",
  "prompt_version": "v1",
  "confidence": null,
  "metadata": { "latency_ms": 1, "retry_count": 0, "is_demo": true },
  "message": null
}
```

Does **not** return an itinerary. On provider failure: `llm_available=false`,
preferences `null`, planner remains usable with manual fields.

### Optional NL on planning endpoints

`natural_language_preferences` may be sent on:

- `POST /trips/plan`
- `POST /trips/schedule`
- `POST /trips/weather-aware-schedule`

Merge precedence: **explicit JSON fields > LLM-inferred > system defaults**.
Responses include `preference_metadata` (provenance + extraction stats).

See [`docs/llm.md`](llm.md).

---

## Explanation (Phase 10)

### `POST /api/v1/trips/explanation`

Request (prefer the full weather-aware response):

```json
{
  "weather_aware": { "...WeatherAwareScheduleResponse..." }
}
```

Also accepts `schedule` or `plan`. Response includes `overview`, `days`,
`place_reasons`, `exclusions`, `tradeoffs`, `weather_notes`,
`scheduling_notes`, `algorithm_notes`, plus metadata
(`used_fallback`, `prompt_version`, `latency_ms`, …).

### Optional attach

Set `include_explanation: true` on `POST /trips/weather-aware-schedule` to
receive `explanation` on the same response. Trip generation still succeeds if
narration fails.

