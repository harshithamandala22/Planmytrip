# Algorithm Insights / Playground (Phase 12)

Educational visualization over the **same** deterministic algorithm
implementations used by the production planner.

```text
                    Algorithm Insights
                           │
             ┌─────────────┴──────────────┐
             │                            │
       Shortest Path                 Multi-Stop
             │                            │
       ┌─────┴─────┐              ┌──────┴────────┐
       │           │              │       │        │
   Dijkstra       A*          TSP DP    NN      2-opt
       │           │              │       │        │
       └─────┬─────┘              └──────┼────────┘
             │                            │
             └────────────┬───────────────┘
                          ↓
                     Metrics/Trace
                          ↓
                    Visualization
```

## Production vs playground

| Mode | Trace | Purpose |
|---|---|---|
| Production plan/schedule | `include_trace=false` (default) | Lean responses |
| Algorithm Insights | `include_trace=true` | Exploration order, NN steps, history |

Algorithms are **never** reimplemented in TypeScript. Metrics come from real
backend runs (measured `execution_time_ms`, `nodes_explored`, etc.).

## APIs

| Endpoint | Role |
|---|---|
| `GET /api/v1/algorithms/catalog` | Complexity cards, `TSP_BITMASK_MAX_N`, DP growth table |
| `POST /api/v1/algorithms/compare` | Dijkstra vs A* (+ optional exploration_order, graph places) |
| `POST /api/v1/algorithms/compare-multi-stop` | DP / NN / NN+2-opt (+ optional construction_steps) |

## Frontend

Route: `/algorithms`

Components under `frontend/src/components/algorithms/`:

- Overview cards, shortest-path step player, multi-stop table
- TSP / NN / 2-opt visualizers, complexity explorer, decision tree

Itinerary trip summary links here with `?algorithm=…`.

See also [`docs/algorithms.md`](algorithms.md) and [`docs/frontend.md`](frontend.md).
