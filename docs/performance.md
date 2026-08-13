# Performance

This document separates **algorithmic complexity** from **environment-dependent
wall-clock times**. CI does not enforce brittle millisecond thresholds.

## Algorithmic complexity

| Algorithm | Time | Notes |
|---|---|---|
| Dijkstra | O((V+E) log V) | Binary heap |
| A* | O((V+E) log V) | Fewer nodes explored when heuristic helps |
| TSP DP Bitmask | O(N² · 2ᴺ) | Exact; capped by `TSP_BITMASK_MAX_N` (default 12) |
| Nearest Neighbor | O(N²) | Construction heuristic |
| 2-opt | O(K · N²) | Local improvement; `K ≤ TWO_OPT_MAX_ITERATIONS` |
| Selection knapsack | O(N · W) | Used when optional N ≤ `SELECTION_KNAPSACK_MAX_N` |

## Scalability safeguards

- Exact DP is never run for `N > TSP_BITMASK_MAX_N` (including explicit
  `algorithm=DP_BITMASK` requests — they are downgraded to NN+2-opt).
- API accepts at most `MULTI_STOP_MAX_N` intermediate stops (default 100).
- Route optimization uses a **single matrix call**, not N² individual routes.
- Weather forecasts are cached (`WEATHER_CACHE_TTL_SECONDS`).
- Route matrices are cached (`ROUTE_CACHE_TTL_SECONDS`).

## Benchmark methodology

Optional suite (not in default CI):

```bash
cd backend
pytest -m benchmark
```

| Suite | Inputs |
|---|---|
| Dijkstra | Grids ~50–1000 nodes (soft upper bound) |
| TSP DP | N = 4…12 |
| NN / 2-opt | N = 20, 50, 100 |

Reported `execution_time_ms` values in Algorithm Insights are **measured** from
real local runs and will vary by machine.

## Caching behavior

```text
Redis available     → Redis TTL cache
Redis unavailable   → in-process TTL fallback
TTL = 0             → caching disabled for that write
```

Cache keys include travel mode / place identity / forecast location+dates so
driving results cannot be returned for walking requests.

**Tradeoff:** concurrent identical misses may stampede (duplicate provider
calls). Acceptable for this portfolio scale; no distributed lock.

## Provider call reduction

| Concern | Approach |
|---|---|
| Multi-stop routing | One `build_matrix` per problem |
| Weather for nearby stops | Shared forecast for destination lat/lon |
| LLM explanation | One trip-level call (+ bounded schema retries) |
| Preference extraction | One call (+ bounded schema retries) |

## Frontend

- Map layers memoized; day filter does not recompute itinerary
- Algorithm Insights requests traces only in the playground (`include_trace=true`)
- Map tile failure falls back to timeline-only UI

## Known bottlenecks

- Exact DP growth is exponential — keep `TSP_BITMASK_MAX_N ≤ 12` for demos
- Cold Google/OpenWeather calls dominate latency when `DEMO_MODE=false`
- Large `include_trace` exploration orders increase payload size
