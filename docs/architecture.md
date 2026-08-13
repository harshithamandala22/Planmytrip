# Architecture

## Status

**Phase 14 complete** — portfolio polish, documentation, Demo Mode UX, and a
live Google Places HTTP adapter (mocked in CI). The product remains a
DSA-first travel optimization engine with LLM interpretation/explanation only.

| Phase | Question |
|---|---|
| 5 | What order should selected places be visited? |
| 6 | Which places should be included? |
| 7 | What schedule is time-feasible? |
| 8 | When is each place most suitable given weather? |
| 9 | What structured preferences did the user mean? |
| 10 | How do we explain the deterministic result? |
| 11 | How do we visualize the result on a map + timeline? |
| 12 | How do we demonstrate and compare the DSA engines? |
| 13 | How do we harden testing, caching, and failure paths? |
| 14 | How do we package this for demos, GitHub, and interviews? |

## System overview

```text
                           ┌──────────────────────┐
                           │      React UI        │
                           │ Planner / Map /      │
                           │ Timeline / Insights  │
                           └──────────┬───────────┘
                                      │
                                      ↓
                           ┌──────────────────────┐
                           │     FastAPI API      │
                           └──────────┬───────────┘
                                      │
                     ┌────────────────┼────────────────┐
                     │                │                │
                     ↓                ↓                ↓
              Planning Engine   Weather Engine    LLM Layer
                     │                │                │
                     ↓                ↓                ↓
             Selection Engine    Weather API    Preference Parsing
                     │                              Explanation
                     ↓
             Optimization Engine
                     │
        ┌────────────┼────────────┐
        ↓            ↓            ↓
     Graph       Multi-stop    Scheduling
        │            │            │
   Dijkstra/A*   TSP/NN/2-opt   Time Windows
        │            │            │
        └────────────┼────────────┘
                     ↓
              Deterministic Plan
                     ↓
                Explanation
                     ↓
                   Map
```

```mermaid
flowchart TB
  UI[React UI] --> API[FastAPI]
  API --> Plan[Planning / Selection]
  API --> Weather[Weather Engine]
  API --> LLM[LLM Layer]
  Plan --> Opt[Optimization Engine]
  Opt --> Graph[Dijkstra / A*]
  Opt --> Multi[TSP DP / NN / 2-opt]
  Opt --> Sched[Scheduler]
  Sched --> Weather
  Plan --> LLM
  Sched --> LLM
  Sched --> Map[Map DTO]
  Map --> UI
```

## LLM vs deterministic engine

```text
                    LLM
                 /       \
                /         \
      Interpretation     Explanation
             ↓               ↑
       Preferences      Final Itinerary
             ↓               │
             └───────┬───────┘
                     │
                     ↓
          DETERMINISTIC ENGINE
                     │
       ┌─────────────┼─────────────┐
       ↓             ↓             ↓
    Selection     Routing       Scheduling
       │             │             │
       ↓             ↓             ↓
   Constraints   Dijkstra/A*   Time Windows
                 TSP/NN/2-opt
                     │
                     ↓
               Weather Engine
                     │
                     ↓
              Final Itinerary
```

**The LLM never controls route optimization, place ordering, scheduling, or
constraint enforcement.**

## Project structure

```text
backend/
├── app/
│   ├── algorithms/     # Graph, Dijkstra, A*, TSP, NN, 2-opt, selection, scheduling, weather scoring
│   ├── optimization/   # Strategy selection, feasibility
│   ├── domain/         # Place, Route, Weather, Planning models
│   ├── services/       # Application orchestration
│   ├── providers/      # Places / Routes / Weather / LLM adapters
│   ├── llm/            # Prompts + schemas
│   ├── api/            # FastAPI routers + schemas
│   ├── db/             # SQLAlchemy + Alembic
│   └── core/           # Config, cache, logging, middleware, exceptions
frontend/
├── src/
│   ├── components/     # Planner, itinerary, map, algorithms, UI
│   ├── pages/          # Landing, Planner, Algorithm Insights
│   ├── hooks/
│   ├── lib/            # API client, formatters
│   └── types/
docs/                   # Architecture, algorithms, API, demo, interview notes
```

## Providers

| Provider | Demo | Live |
|---|---|---|
| Places | Seeded Chennai catalog | Google Geocoding + Places HTTP |
| Routes | Haversine / demo matrix | Google Routes API |
| Weather | Deterministic forecast | OpenWeather |
| LLM | Rule/demo extraction + explanation | OpenAI structured output |

`DEMO_MODE=true` never calls live providers. Live mode never silently falls
back to demo.

## Reliability (Phase 13+)

- Timeouts + bounded retries (`PROVIDER_MAX_RETRIES`)
- Rate limits → HTTP 429
- Redis → in-process TTL cache fallback
- Request IDs (`X-Request-ID`)
- `/health/live` + `/health/ready`
- TSP / multi-stop input caps

See [`production-readiness.md`](production-readiness.md) and
[`performance.md`](performance.md).
