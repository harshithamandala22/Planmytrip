# Frontend (Phases 11–14)

The React planner is a **presentation layer** over the deterministic backend
itinerary. It must never independently recalculate routes, travel times,
ordering, scheduling, weather decisions, or optimization.

Phase 12 adds **Algorithm Insights** (`/algorithms`): educational visualization
of real backend algorithm runs. See
[`docs/algorithm-playground.md`](algorithm-playground.md).

```text
                    ┌──────────────┐
                    │ Backend Plan │
                    └──────┬───────┘
                           ↓
                 ┌──────────────────┐
                 │ Itinerary Model  │
                 └───────┬──────────┘
                         ↓
              ┌──────────┴───────────┐
              ↓                      ↓
        Interactive Map          Timeline
              │                      │
              └──────────┬───────────┘
                         ↓
                   Selected Stop
                         ↕
                  Synchronized UI
```

## Map architecture

| Piece | Role |
|---|---|
| `MapItinerary` (API `map`) | Backend DTO: markers, segments, bounds, geometry flags |
| `TravelMap` | Leaflet/React-Leaflet renderer |
| `MapControls` | All Days / Day N filter |
| `MapRouteLayer` | Polyline segments from backend geometry |
| `MapFallback` | Itinerary remains usable if tiles/map fail |

Provider choice: **Leaflet + OpenStreetMap tiles**.

- Works in `DEMO_MODE` without Google Maps credentials
- Uses backend coordinates + route geometry (never scraped Maps URLs)
- Abstraction stays thin: map components consume the normalized `MapItinerary`
  model; swapping tile/provider later does not require planning changes

## Route geometry

Geometry arrives on each `map.segments[].geometry` as `[lat, lon][]` with
`geometry_source`:

| Source | Meaning |
|---|---|
| `PROVIDER` | Decoded from Google Routes polyline (live mode) |
| `DEMO_SYNTHETIC` | Deterministic curved interpolation (demo / missing provider geom) |
| `NONE` | No path — markers only |

The frontend draws provided geometry; it does **not** invent road networks.

## Timeline architecture

| Component | Purpose |
|---|---|
| `TripSummary` | Trip-level metrics from schedule summary + plan |
| `DaySummary` | Per-day stops / travel / cost / weather |
| `ItineraryTimeline` | Ordered STOP / TRAVEL / MEAL / BREAK / WAIT |
| `ItineraryStop` | Compact stop + expandable details |
| `TravelSegment` | Backend travel minutes / distance / mode |
| `ExcludedPlaces` | Phase 6 exclusion / unscheduled reasons |
| `InfeasiblePanel` | Feasibility + relaxations when plan is infeasible |
| `ExplanationPanel` | Phase 10 overview / day / place reasons |

## State

Local selection state (`useItinerarySelection`):

- `selectedDay` — `"all"` or day number
- `selectedStopId` — syncs map marker ↔ timeline item
- `expandedStopId` — collapsible stop details
- `selectedSegmentKey` — highlights a route segment

No global store is required; trips remain request-based (no persistence yet).

## Day filtering

Changing the day filter updates **both** map markers/polylines and the
visible timeline days. Sequence numbers are per-day (from the map DTO /
timeline STOP order).

## Map ↔ timeline synchronization

- Marker click → `selectedStopId` → timeline highlight + scroll
- Timeline stop click → `selectedStopId` → map pan + marker highlight
- Travel segment click → segment highlight on the map when geometry exists

## Demo mode

With `DEMO_MODE=true`:

- Schedule API returns `map` with synthetic geometry (`is_demo_geometry: true`)
- OSM tiles load without keys (network permitting)
- Weather / LLM / explanation degrade gracefully; timeline stays complete

## Failure handling

| Failure | UI behavior |
|---|---|
| Map/tiles unavailable | `Map unavailable` banner; timeline fully usable |
| Geometry missing | Markers shown; note that exact routing is unavailable |
| Weather unavailable | “Weather unavailable” copy; no fabricated conditions |
| LLM explanation unavailable | Deterministic Phase 10 fallback / refresh CTA |

## Performance

- Markers / polylines memoized (`memo` + stable keys)
- Day filter reduces rendered markers/segments
- No clustering yet (itineraries are small)
- Avoid recomputing itinerary metrics in React — display backend fields only

## Algorithm Insights (Phase 12)

Route: `/algorithms` (`AlgorithmComparisonPage`).

Components under `src/components/algorithms/` render catalog cards, shortest-
path / multi-stop comparisons, SVG graph + step player, TSP/NN/2-opt
visualizers, complexity explorer, and the AUTO decision tree. All metrics
come from `GET /algorithms/catalog` and compare APIs with `include_trace=true`.

`TripSummary` links “Explore algorithms →” with `?algorithm=` from the plan.

## Tests

- Map: markers, selection, day filter, routes, fallback
- Timeline: order, travel/meals, expansion, day switch
- Sync: timeline ↔ map selection and day changes
- Algorithms: cards, graph viz, multi-stop comparison table
