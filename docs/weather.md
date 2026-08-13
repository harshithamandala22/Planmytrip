# Weather & Best-Time Engine (Phase 8)

Phase 8 makes Phase 7 itineraries weather-aware without merging weather into TSP
or hard feasibility scheduling.

```mermaid
flowchart TD
  P7[Phase 7 Itinerary]
  Prov[Weather Provider]
  Norm[Normalized Forecast]
  Suit[Weather Suitability]
  Visit[VisitScore place,time]
  Best[Best-Time Engine]
  Aware[Weather-Aware Schedule]

  P7 --> Prov
  Prov --> Norm
  Norm --> Suit
  Suit --> Visit
  Visit --> Best
  Best --> Aware
```

## Provider abstraction

```text
WeatherProvider
  ├── DemoWeatherProvider   (DEMO_MODE=true — deterministic, no keys)
  └── OpenWeatherProvider   (DEMO_MODE=false — OpenWeather 2.5 forecast)
```

Selection is configuration-driven (`DEMO_MODE`, `WEATHER_PROVIDER`,
`WEATHER_API_KEY`). Algorithms never import a concrete adapter.

## Models

- `WeatherSnapshot` — hourly normalized reading
- `DailyWeatherSummary` — min/max, rain, dominant condition, outdoor suitability
- `WeatherForecast` — shared city/area forecast reused across attractions
- `VisitScore` / `BestVisitTime` — explainable scoring outputs

Conditions are normalized to: `CLEAR`, `PARTLY_CLOUDY`, `CLOUDY`, `RAIN`,
`HEAVY_RAIN`, `STORM`, `SNOW`, `FOG`, `UNKNOWN`.

## Caching

Forecasts are cached by rounded lat/lon + date range + provider
(`WEATHER_CACHE_TTL_SECONDS`). One forecast serves all attractions in the area.

## Scoring

`WeatherSuitabilityEngine` scores indoor/outdoor exposure against temperature,
feels-like, rain probability/amount, wind, and condition.

`VisitScoreEngine` combines:

```text
preference + weather + time_window + comfort + opening_hours
```

Weights live in Settings (`VISIT_SCORE_WEIGHT_*`). Comfort thresholds are
configurable (not Chennai-hardcoded).

Hard constraints (MUST VISIT, opening hours, day boundaries, avoided hours)
remain authoritative — weather never overrides them.

## Best time & rescheduling

`BestTimeEngine` scans feasible slots (opening hours + avoided windows), ranks
by VisitScore, and returns recommended / alternative / avoid windows with
deterministic reasons.

Rescheduling only moves a stop when improvement ≥
`MIN_WEATHER_RESCHEDULE_IMPROVEMENT` and the new slot fits neighbors/day bounds.

## Failure mode

If the weather provider fails (missing key, timeout, rate limit, malformed JSON):

```text
weather.available = false
```

Phase 7 schedule is retained. No invented weather. No pretend optimization.

## Complexity

| Step | Complexity |
|---|---|
| Weather retrieval | O(1) provider call per trip area (+ cache) |
| Suitability / VisitScore | O(P · T) |
| Best-time scan | O(P · T) with optional sort O(P · T log T) |

P = places, T = candidate time slots per day.
