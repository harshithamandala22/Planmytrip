# LLM Layer (Phases 9–10)

The LLM has two allowed jobs — and nothing else:

| Role | Flow |
|---|---|
| Interpret preferences | Natural language → validated structured preferences |
| Explain results | Deterministic itinerary → grounded narration |

```text
Natural Language
       ↓
LLM
       ↓
Structured Preferences
       ↓
Validation
       ↓
Deterministic Planner
```

```text
Deterministic Itinerary
       ↓
Explanation Context
       ↓
LLM
       ↓
Structured Explanation
       ↓
Grounding Validation
       ↓
User
```

> **The LLM never controls route optimization, place ordering, scheduling, or
> constraint enforcement.**

DSA / Planning / Scheduling / Weather engines remain the sole source of truth.

---

## Phase 9 — Preference extraction

See earlier sections historically; summary:

- `CONSTRAINT_EXTRACTION_PROMPT_VERSION = "v1"`
- `POST /api/v1/constraints/parse`
- Merge precedence: **EXPLICIT > LLM > DEFAULT**
- Demo mode works without an API key

```mermaid
flowchart TD
  NL[User Natural Language]
  LLM[LLM Provider]
  Prefs[Structured Preferences]
  Schema[Schema Validation]
  Xlate[Constraint Translator]
  Plan[Existing Deterministic Planner]
  Sel[Selection]
  Opt[Route Optimization]
  Sched[Scheduling]
  Wx[Weather]
  Out[Itinerary]

  NL --> LLM --> Prefs --> Schema --> Xlate --> Plan
  Plan --> Sel --> Opt --> Sched --> Wx --> Out
```

---

## Phase 10 — Itinerary explanation

### Pipeline

```mermaid
flowchart TD
  Det[Deterministic Itinerary]
  Ctx[Explanation Context]
  LLM[LLM Provider]
  Struct[Structured Explanation]
  Ground[Fact Validation]
  FE[Frontend]

  Det --> Ctx --> LLM --> Struct --> Ground --> FE
```

```text
Structured Planning Result
        ↓
Explanation Context Builder
        ↓
       LLM
        ↓
Structured Explanation
        ↓
Schema + Fact Grounding
        ↓
Frontend  (or deterministic template fallback)
```

### Provider methods

```text
LLMProvider
    ├── extract_preferences(...)     # Phase 9
    └── generate_explanation(...)    # Phase 10
```

Same adapters: `DemoLLMProvider`, `OpenAIProvider`, `GeminiProvider`
(`LLM_PROVIDER=openai|gemini|demo`). Extraction and explanation prompts are
**never mixed**.

### Prompt versioning

| Constant | File |
|---|---|
| `CONSTRAINT_EXTRACTION_PROMPT_VERSION` | `app/llm/prompts.py` |
| `ITINERARY_EXPLANATION_PROMPT_VERSION` | `app/llm/explanation_prompts.py` |

Explanation system prompt forbids creating/reordering/adding/removing stops,
inventing weather, or calling tools.

### Context schema

`ItineraryExplanationContext` is a clean serializable DTO built from plan /
schedule / weather-aware JSON. It contains only established facts:

- selection (selected / excluded / reasons)
- route + optimization metadata
- schedule stops + scheduling reasons
- weather availability + VisitScore reasons / best times
- preference provenance (when present)

No ORM objects, API keys, or provider SDKs are sent to the LLM.

### Structured output

`ItineraryExplanationModel` (`extra="forbid"`):

- `overview`
- `days[]` (summary + highlights)
- `place_reasons[]`
- `selection_explanations[]`
- `exclusions[]`
- `tradeoffs[]`
- `weather_notes[]`
- `scheduling_notes[]`
- `algorithm_notes[]`

### Fact grounding

After schema validation, a lightweight grounding layer rejects contradictions such as:

- selected place described as excluded
- MUST VISIT described as dropped
- unknown `place_id`
- algorithm family mismatch
- weather optimization claims when `weather.available=false`

### Retry / fallback

1. Generate structured explanation (one trip-level call)
2. Schema validate
3. Ground against context
4. On failure: at most `LLM_MAX_RETRIES` corrective retries
5. If still invalid / provider down: **deterministic template explanation**

Trip generation always succeeds even if explanation fails.

### Demo mode

`DemoLLMProvider.generate_explanation` builds narration from the **actual**
context via the same template engine (deterministic, no fake itinerary).

### API

#### `POST /api/v1/trips/explanation`

Request (prefer richest payload):

```json
{ "weather_aware": { "...WeatherAwareScheduleResponse..." } }
```

Also accepts `schedule` or `plan` alone.

Response: structured explanation + metadata (`latency_ms`, `used_fallback`,
`prompt_version`, `grounding_success`, …).

#### Optional attach

`include_explanation: true` on `POST /trips/weather-aware-schedule` attaches
`explanation` to the response. Explanation failures do **not** fail the trip.

### Frontend

Schedule panel: **Why this itinerary?** overview, day summaries, exclusions,
algorithm/weather notes, and per-stop **Why here?** expanders.

---

## Security & privacy

- No tool calling
- Minimum required itinerary facts only
- No API keys / secrets / raw DB objects in prompts
- Do not log full prompts/responses by default
- Untrusted context wrapped in tags; validation remains authoritative

## Phase 11+ presentation (done)

Interactive map, polished timeline, and map route rendering are implemented
in the frontend. They remain presentation-only — **not** LLM planning,
tool-calling agents, or conversational replanning.
