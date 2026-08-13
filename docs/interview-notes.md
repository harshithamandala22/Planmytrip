# Interview Notes

Concise answers aligned with the **actual** implementation.

### Why Dijkstra?
Exact shortest paths on non-negative weighted graphs (distance / travel time / cost). Binary-heap priority queue; complexity O((V+E) log V). Implemented in `app/algorithms/shortest_path/dijkstra.py`.

### Why A*?
Same optimality class when the heuristic is admissible, typically exploring fewer nodes on spatial graphs. Travel-time heuristic uses configured max speed (`ASTAR_MAX_SPEED_KMH`).

### Why TSP DP?
Exact open/closed tours for small stop counts via bitmask DP O(N² 2ᴺ). Optimal route reconstruction via parent pointers.

### Why not TSP for 100 locations?
Exponential state space. `TSP_BITMASK_MAX_N` (default 12) caps exact DP. Larger N uses Nearest Neighbor + 2-opt. Explicit DP requests over the threshold are auto-downgraded.

### Why NN + 2-opt?
NN builds a feasible tour in O(N²). 2-opt improves locally and **never worsens** cost; start/end stay fixed.

### Why is the LLM not allowed to optimize?
Correctness, auditability, and reproducibility. LLMs are non-deterministic and can violate hard constraints. The LLM outputs structured preferences / explanations only; engines enforce constraints.

### How do you handle weather failure?
`WeatherAwareSchedulingService` catches provider errors and returns the Phase 7 schedule with `weather.available=false`. No invented weather.

### How do you prevent API cost explosion?
One route matrix per problem (not N² `computeRoute`s); Redis + memory TTL caches for routes/weather/places; shared forecast for a destination; bounded LLM calls (one extraction, one explanation + schema retries).

### How does caching work?
Redis first; on failure, in-process TTL cache. Keys include mode/location/dates. TTL=0 disables writes.

### How do you handle 429?
Providers map rate limits to `RateLimitedError` (HTTP 429). Transient 429/5xx/timeouts retry with bounded `PROVIDER_MAX_RETRIES` (no retry on 400/401).

### How do you guarantee MUST VISIT?
Selection never drops MUST places. If the MUST set alone is infeasible → `feasible=false` / HTTP 409 with violations and relaxation suggestions.

### What happens when constraints are impossible?
Structured infeasibility (409 or `feasible=false`) — no fake itinerary. UI shows conflicts and suggestions.

### How do you prevent prompt injection?
Schema-validated structured output (`extra=forbid` style models), bounded corrective retries, grounding checks on explanations, deterministic fallbacks. Injection text cannot invent itinerary authority.

### Why provider abstractions?
`PlaceProvider` / `RouteProvider` / `WeatherProvider` / `LLMProvider` isolate HTTP and enable Demo Mode without changing algorithms or services.

### How does the frontend stay synchronized?
Itinerary comes from the backend DTO. Map and timeline share selection state (`selectedStopId`, day filter). Frontend never recalculates routes or order.

### Biggest scalability limitations?
Exact TSP remains exponential; live Google Places/Routes/Weather need credentials and quotas; no multi-tenant auth or persisted trips yet; cache stampede protection is best-effort.

---

## Resume-ready blurb

Built a constraint-aware travel optimization engine combining Dijkstra, A*, TSP dynamic programming, greedy heuristics, 2-opt, time-window scheduling, weather-aware scoring, and grounded LLM preference interpretation/explanation — with caching, provider retries, Docker deployment, and Algorithm Insights visualization.
