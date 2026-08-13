# Optimization Pipeline

This document describes how Phase 6 (selection), Phase 5 (ordering), and
Phase 7 (scheduling) work together — and why they stay separate.

## Three different problems

| Layer | Question | Engine |
|---|---|---|
| Selection (Phase 6) | Which places should be included? | Ranking + knapsack/greedy + feasibility |
| Ordering (Phase 5) | In what order should selected places be visited? | TSP DP / NN / 2-opt |
| Scheduling (Phase 7) | On which day / at what time? | Greedy day-pack + earliest feasible slot |

TSP must **not** decide MUST VISIT, budgets, opening hours, or day assignment.
Selection must **not** invent tour order. Scheduling must **not** replace TSP.

## Pipeline

```mermaid
flowchart TD
  UserPlaces[User Places]
  Priority[Priority Classification]
  Validate[MUST VISIT Feasibility]
  Rank[Candidate Ranking]
  Select[Candidate Selection]
  Matrix[Route Matrix]
  TSP[TSP / NN / 2-opt]
  Route[Optimized Route]
  Feas[Post-route Feasibility]
  Adjust[Optional drop + re-optimize]

  UserPlaces --> Priority
  Priority --> Validate
  Validate -->|feasible| Rank
  Validate -->|infeasible| Stop[Return infeasible + relaxations]
  Rank --> Select
  Select --> Matrix
  Matrix --> TSP
  TSP --> Route
  Route --> Feas
  Feas -->|ok| Done[TripPlanResult]
  Feas -->|optional travel limits| Adjust
  Adjust --> Matrix
```

## Priority semantics

```text
MUST_VISIT  → always retained when the MUST set itself is feasible
NICE_TO_HAVE → high preference; may be excluded with a reason code
DISCOVERED → considered after NICE_TO_HAVE; lowest priority tier
```

MUST VISIT places are never silently dropped. If the MUST set alone violates
a hard constraint (budget, max attractions, visit duration), the plan is
**infeasible** and relaxation suggestions are returned.

## Hard vs soft constraints

**Hard** (violation → infeasible or exclusion before acceptance):

- MUST VISIT set integrity
- `max_budget`
- `max_attractions`
- `max_visit_duration_minutes`
- `max_total_travel_time_minutes` / `max_total_distance_km` (evaluated on the
  Phase 5 route metrics)

**Soft** (affect scoring only):

- rating / popularity preferences
- interest match
- proximity preference
- objective bonuses (BALANCED, RELAXED, BUDGET_FRIENDLY, …)

Opening hours, preferred hours, weather, and multi-day windows are **not**
enforced in Phase 6 selection — they are applied later by Phase 7 scheduling
and Phase 8 weather-aware scoring.

## Candidate ranking

Optional places receive a configurable weighted score:

```text
CandidateScore =
  w_interest · interest_match
  + w_rating · rating
  + w_popularity · popularity
  + w_proximity · proximity
  + priority_bonus
  + objective_bonus
  − travel_penalty
```

Weights live in Settings (`SCORE_WEIGHT_*`, `CANDIDATE_RANKING_TOP_N`, …) —
not scattered magic numbers.

Travel overhead uses the existing route matrix when available (no external
API calls inside selection loops).

## Selection algorithm

1. Validate MUST VISIT against hard place-set constraints.
2. Rank NICE_TO_HAVE then DISCOVERED; truncate to `CANDIDATE_RANKING_TOP_N`.
3. Pack optional candidates with remaining budget / time / attraction slots:
   - 0/1 knapsack on visit minutes when N is small (`SELECTION_KNAPSACK_MAX_N`)
   - greedy-by-value-density otherwise
4. Pass selected IDs to Phase 5 `optimize_multi_stop`.
5. Re-check travel time / distance on the real route; if optional places cause
   hard travel violations, drop lowest-score optionals iteratively and re-run
   Phase 5 (MUST never dropped).

## Objectives (selection behavior)

| Objective | Selection bias |
|---|---|
| `BALANCED` | Default weights |
| `MINIMUM_TRAVEL` | Stronger proximity / travel penalty |
| `MAXIMUM_EXPERIENCES` | Prefer more / popular candidates within limits |
| `BUDGET_FRIENDLY` | Prefer lower approximate cost |
| `RELAXED` | Fewer attractions, shorter visits, higher quality |

## Complexity / performance

Selection scales better than TSP:

```text
~100 discovered → rank → top N → knapsack/greedy → TSP on selected only
```

Do not run exponential DP over the full discovered set. TSP still uses
`TSP_BITMASK_MAX_N` for exact vs heuristic ordering of the **selected** set.

## Phase 7 scheduling

```mermaid
flowchart TD
  Selected[Selected Places]
  Route[Optimized Route]
  DayAssign[Day Assignment]
  OpenHours[Opening Hours]
  Travel[Travel Times]
  Meals[Meals / Breaks]
  Validate[Daily Constraint Validation]
  Itinerary[Multi-Day Itinerary]

  Selected --> Route
  Route --> DayAssign
  DayAssign --> OpenHours
  OpenHours --> Travel
  Travel --> Meals
  Meals --> Validate
  Validate --> Itinerary
```

- Preserve Phase 5 relative order; pack by duration/travel load (not equal counts).
- Hard: opening hours, day boundaries, daily travel/distance, MUST integrity.
- Soft: preferred hours, utilization, meal compatibility (scheduling score).
- Optional places may be left `unscheduled` with reason codes; MUST never silently dropped.

## Phase 8 weather layer

Phase 7 remains the feasibility baseline. Phase 8 scores slots with weather,
proposes best times, and may shift stop clocks when improvement ≥
`MIN_WEATHER_RESCHEDULE_IMPROVEMENT` without breaking hard constraints.

See `docs/weather.md`.

## Phases 9–10 LLM (not optimization)

- Phase 9: extract structured preferences (explicit fields still win).
- Phase 10: narrate the finished plan with schema + fact grounding; fallback
  templates if the LLM fails. Explanation never mutates the itinerary.

See `docs/llm.md`.

## Phase 11 presentation (not optimization)

Map markers/segments and the timeline UI only **display** the schedule and
route metrics produced above. Geometry may be provider polylines or labeled
demo synthetic paths — never recomputed as a competing optimizer in the UI.

See [`docs/frontend.md`](frontend.md).

## Phase 12 Algorithm Insights

Playground APIs (`/algorithms/catalog`, compare endpoints with optional
`include_trace`) expose measured metrics and traces for visualization.
Production planning still uses `include_trace=false` by default.

See [`docs/algorithm-playground.md`](algorithm-playground.md).

## Phase 13 safeguards

- Explicit `DP_BITMASK` requests with `N > TSP_BITMASK_MAX_N` are downgraded
  to NN+2-opt (never run unbounded exact DP).
- `MULTI_STOP_MAX_N` rejects oversized API requests.
- Provider HTTP retries/timeouts are configuration-driven.

See [`docs/performance.md`](performance.md) and
[`docs/production-readiness.md`](production-readiness.md).
