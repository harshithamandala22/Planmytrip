# Intelligent Travel Planning & Route Optimization Engine

**DSA + Optimization + AI + Real-world APIs**

> A constraint-aware travel planning engine that combines graph algorithms,
> dynamic programming, route heuristics, scheduling, weather intelligence and
> LLM-based preference interpretation to generate explainable multi-day
> itineraries.

This is **not** an AI travel chatbot. The LLM interprets preferences and
explains results. Deterministic engines select places, optimize routes,
schedule visits, and score weather.

> Status: **Phase 14 complete** — interview-ready portfolio release.
>
> Docs index: [`docs/architecture.md`](docs/architecture.md) ·
> [`docs/algorithms.md`](docs/algorithms.md) ·
> [`docs/algorithm-architecture.md`](docs/algorithm-architecture.md) ·
> [`docs/algorithm-playground.md`](docs/algorithm-playground.md) ·
> [`docs/api.md`](docs/api.md) · [`docs/optimization.md`](docs/optimization.md) ·
> [`docs/weather.md`](docs/weather.md) · [`docs/llm.md`](docs/llm.md) ·
> [`docs/frontend.md`](docs/frontend.md) · [`docs/performance.md`](docs/performance.md) ·
> [`docs/production-readiness.md`](docs/production-readiness.md) ·
> [`docs/demo-script.md`](docs/demo-script.md) ·
> [`docs/interview-notes.md`](docs/interview-notes.md) ·
> [`docs/release-checklist.md`](docs/release-checklist.md) ·
> [`docs/database.md`](docs/database.md)

## Why This Project?

Typical demos ask an LLM to invent a trip. Real travel planning is:

- combinatorial (visit order)
- constrained (budget, hours, must-visit)
- physical (travel time, weather)
- explainable (why this stop, why this day)

This repository implements those engines explicitly — then wraps them in a
full-stack app with maps, Algorithm Insights, caching, and failure handling.

## Key Features

| Capability | Implementation |
|---|---|
| Place discovery | `PlaceProvider` (Demo / Google Places) |
| Route finding | Dijkstra / A* |
| Multi-stop optimization | TSP DP / Nearest Neighbor / 2-opt |
| Attraction selection | Constraint-aware scoring + knapsack |
| Scheduling | Time-window scheduler + meals/breaks |
| Weather | Forecast + suitability + best-time |
| Natural language | Structured LLM extraction |
| Explanation | Grounded LLM narration + fallback |
| Visualization | Leaflet map + itinerary timeline |
| Algorithm analysis | Interactive Algorithm Insights |
| Reliability | Retry / cache / Redis fallback / 429 |
| Deployment | Docker Compose + Alembic |

## System Architecture

```text
React UI → FastAPI → Planning / Weather / LLM
                ↓
         Optimization Engine
         (Dijkstra, A*, TSP, NN, 2-opt, Scheduler)
                ↓
         Deterministic itinerary → Map + Explanation
```

Full diagrams: [`docs/architecture.md`](docs/architecture.md).

## DSA Algorithms

| Algorithm | Why it exists |
|---|---|
| **Dijkstra** | Exact shortest path on non-negative travel graphs |
| **A*** | Optimal paths with fewer expansions when heuristics help |
| **TSP DP** | Exact multi-stop order for small N |
| **Nearest Neighbor** | Fast construction for larger N |
| **2-opt** | Local improvement that never worsens the tour |

Exact DP is capped by `TSP_BITMASK_MAX_N` (default 12). See
[`docs/algorithm-architecture.md`](docs/algorithm-architecture.md).

> The project implements core optimization algorithms itself so correctness,
> complexity, and tradeoffs can be demonstrated independently of external
> optimization services.

## Optimization Strategy

1. **Select** attractions under MUST / NICE / DISCOVERED + constraints  
2. **Order** with DP or NN+2-opt  
3. **Schedule** into days with opening hours, meals, breaks  
4. **Rescore** outdoor times with weather when available  

MUST VISIT is never silently dropped. Impossible sets return structured
infeasibility (HTTP 409).

## Weather Intelligence

Provider abstraction → cached forecast → outdoor suitability → best-time
scoring → optional reschedule. On failure: keep the schedule, mark weather
unavailable. Details: [`docs/weather.md`](docs/weather.md).

## LLM Architecture

```text
NL → LLM → validated preferences → deterministic planner
Itinerary → LLM → grounded explanation → user
```

The LLM never routes, orders, or schedules. Details: [`docs/llm.md`](docs/llm.md).

## Interactive Map & Algorithm Insights

- Map + timeline share selection state (Leaflet / OSM)
- `/algorithms` visualizes real backend metrics and traces  
  (`include_trace=true` only in the playground)

## Example Demo

Destination **Chennai**, 3 days, MUST: Marina Beach, Fort St. George,
Kapaleeshwarar Temple; NICE: San Thome, Government Museum; preference about
relaxed days and avoiding outdoor midday heat.

Follow [`docs/demo-script.md`](docs/demo-script.md).

## Tech Stack

| Layer | Stack |
|---|---|
| Backend | Python 3.11+, FastAPI, SQLAlchemy, Alembic, Redis, httpx, structlog |
| Frontend | React 18, TypeScript, Vite, Tailwind, React Router, Leaflet |
| Infra | Docker Compose, Postgres 16, Nginx |
| Node | ≥ 20 (`frontend/.nvmrc`) |

## Project Structure

```text
backend/app/{algorithms,optimization,domain,services,providers,llm,api,db,core}
frontend/src/{components,pages,hooks,lib,types}
docs/
docker-compose.yml
```

## Setup

```bash
# Clone, then copy env examples
cp .env.example .env                 # optional root compose vars
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
```

### Environment Variables

See `backend/.env.example`. Important knobs:

| Variable | Role |
|---|---|
| `DEMO_MODE` | `true` = seeded providers (default) |
| `GOOGLE_PLACES_API_KEY` | Live Places when demo is off |
| `GOOGLE_ROUTES_API_KEY` | Live routing |
| `WEATHER_API_KEY` | OpenWeather |
| `OPENAI_API_KEY` / `LLM_API_KEY` | Live OpenAI LLM (`LLM_PROVIDER=openai`) |
| `GEMINI_API_KEY` | Live Gemini LLM (`LLM_PROVIDER=gemini`) |
| `TSP_BITMASK_MAX_N` | Exact TSP threshold (default 12) |
| `PROVIDER_MAX_RETRIES` | Transient HTTP retries |
| `PROVIDER_REQUEST_TIMEOUT_SECONDS` | HTTP timeout |

Never put provider keys in `VITE_*` frontend variables.

## Demo Mode

`DEMO_MODE=true` (default) uses a **deterministic Chennai place dataset**
(~50 attractions) that simulates a Places API — it is not live Google data
and does **not** cover arbitrary cities.

The itinerary is **not** hardcoded. Demo Mode still runs:

```text
place discovery → selection → graph/routes → TSP/NN/2-opt → scheduling → weather → explanation
```

Per-provider overrides (`PLACE_PROVIDER`, `ROUTE_PROVIDER`, `WEATHER_PROVIDER`,
`LLM_PROVIDER`) default to `auto` (follow `DEMO_MODE`). Example mixed setup:

```text
DEMO_MODE=true
PLACE_PROVIDER=demo
ROUTE_PROVIDER=demo
WEATHER_PROVIDER=openweather
LLM_PROVIDER=gemini
```

The UI shows a **Demo Mode** banner when the place/route stack is in demo.

## Running Locally

```bash
# Backend
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload --port 8010

# Frontend
cd frontend
npm install
npm run dev
```

## Docker

```bash
docker compose build
docker compose up
```

- App UI: `http://localhost:5173` (or `FRONTEND_PORT`)
- API: `http://localhost:8010` (or `BACKEND_PORT`)
- Health: `/health/live`, `/health/ready`, `/api/v1/health`

## Testing

```bash
cd backend
pytest                 # fast suite (excludes benchmarks)
pytest -m benchmark    # optional
ruff check app
mypy app

cd frontend
npm test
npm run lint
npm run build
```

## Performance & Production

- [`docs/performance.md`](docs/performance.md) — complexity vs wall-clock  
- [`docs/production-readiness.md`](docs/production-readiness.md) — ops checklist  
- [`docs/release-checklist.md`](docs/release-checklist.md)

## API

See [`docs/api.md`](docs/api.md) for endpoints, examples, and error shapes
(`400/404/409/422/429/503`).

## Architecture Decisions

1. Algorithms live in `app/algorithms` with **zero** provider/HTTP/LLM imports  
2. Providers normalize to domain models only  
3. LLM is interpret + explain — never optimize  
4. Demo and live share interfaces; live never silently falls back to demo  
5. Frontend displays backend itineraries; it does not recalculate routes  

## Known Limitations

- No user accounts / persisted trips  
- Cache stampede protection is best-effort  
- Live providers need valid keys and quotas  
- Exact TSP remains exponential (hard-capped)

## Future Work

Crowd/sentiment signals, collaborative trips, richer live Places UX,
accessibility-aware routing, multi-city tours — intentionally out of scope
for this release.

## Screenshots

See [`docs/screenshots/README.md`](docs/screenshots/README.md) for the capture checklist.

## Resume Blurb

Built a constraint-aware travel optimization engine combining Dijkstra, A*,
TSP dynamic programming, greedy heuristics, 2-opt, time-window scheduling,
weather-aware scoring, and grounded LLM preference interpretation/explanation.

## Interview Prep

- Demo: [`docs/demo-script.md`](docs/demo-script.md)  
- Q&A: [`docs/interview-notes.md`](docs/interview-notes.md)
