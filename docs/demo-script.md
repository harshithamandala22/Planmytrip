# Demo Script (3–5 minutes)

Interview walkthrough for **Intelligent Travel Planning & Route Optimization Engine**.

## Setup

```bash
docker compose up
# Frontend: http://localhost:5173
# API:     http://localhost:8010  (or BACKEND_PORT)
```

Confirm the amber **Demo Mode** banner is visible.

---

### 0:00–0:30 — Problem

> Most “AI travel planners” ask an LLM to invent an itinerary. This project treats planning as constrained optimization over real places, travel times, opening hours, and weather — with algorithms we implement ourselves. The LLM only interprets preferences and explains the result.

Open **Home**. Point at the differentiator strip (LLM → DSA → Scheduler → Weather → Map → Explanation).

---

### 0:30–1:00 — Inputs

Open **Planner**. Enter:

| Field | Value |
|---|---|
| Destination | Chennai |
| Dates | 15 Aug – 17 Aug |
| MUST VISIT | Marina Beach, Fort St. George, Kapaleeshwarar Temple |
| NICE TO HAVE | San Thome Basilica, Government Museum |
| Interests | History, Beaches / Food |
| Travel | Car |
| NL preference (optional) | “I am travelling with my parents. I prefer relaxed days and want to avoid outdoor activities between 12 PM and 4 PM.” |

Parse preferences → show structured interests / avoided hours / pace.

---

### 1:00–2:00 — Generate itinerary

Click **Generate Plan**. Note: loading lists the real pipeline inside **one** backend request — not fake multi-step API calls.

Show:

- Trip summary (days, cost, travel)
- MUST / NICE / DISCOVERED counts
- Weather availability (demo forecast)
- Best-time notes when present
- Excluded places if any

Emphasize: **MUST VISIT is never silently dropped** — impossible constraints return structured infeasibility.

---

### 2:00–2:30 — Map + timeline

- Click a map marker → timeline highlights
- Click a timeline stop → map pans
- Filter Day 1 / Day 2
- Note demo route geometry badge if present

---

### 2:30–3:30 — Algorithm Insights

Click **How was this route optimized?** / open **Algorithms**.

Run:

1. Shortest path **Compare** (Dijkstra vs A*) — real metrics, step exploration
2. Multi-stop **Compare Algorithms** — DP / NN / NN+2-opt
3. Complexity explorer + decision tree (`TSP_BITMASK_MAX_N`)

---

### 3:30–4:00 — LLM boundary

> Preference extraction and explanation use the LLM. Selection, ordering, scheduling, and weather scoring do not. Schema validation + grounding prevent the model from rewriting the plan.

---

### 4:00–5:00 — Engineering

Mention briefly:

- Provider abstraction + Demo Mode
- Redis → memory cache fallback
- Timeouts / retries / 429
- Request IDs
- 272+ backend tests, Docker health/live/ready

---

## Optional failure demo (30s)

Tighten `max_attractions` below MUST count → show **No feasible itinerary** with suggestions.

---

## Manual discovery scenarios (Demo Mode / Chennai)

Demo Mode uses a seeded Chennai catalog (~50 places). It does **not** invent
a fixed Day-1 itinerary — selection, routing, and scheduling still run.

### Scenario A — Basic discovery

> I'm in Chennai for 2 days. Plan a trip for me.

Resolve **Chennai**, set dates, leave MUST empty, keep interests, Generate Plan
(`discover_additional` supplies candidates; optimizer chooses).

### Scenario B — Interest-based

> I'm in Chennai for 2 days. I love history and beaches.

Interests: HISTORY, BEACH → expect beaches + heritage among selected stops.

### Scenario C — MUST VISIT

> I must visit Marina Beach and Fort St. George. Find other places for me.

Add both as MUST; enable discover. MUST preserved; order still optimized.

### Scenario D — Natural language constraints

> Travelling with parents. Relaxed trip, low walking, avoid outdoor 12–4.

Parse preferences → generate. Outdoor heat window respected when feasible.

### Scenario E — Budget

> Keep the trip budget friendly.

Objective / budget preference → lower `price_level` places preferred.

### Scenario F — Impossible constraints

> Visit 20 attractions in 3 hours.

Expect structured infeasibility — not a nonsense itinerary.

### Unsupported city

> I'm in Hyderabad for 2 days.

Demo location resolve should fail with a clear Chennai-only message (never
silently return Chennai attractions).
