import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";

import { InfeasibleDetails } from "@/components/itinerary/InfeasibleDetails";
import {
  ItineraryEmptyState,
  ItineraryResultView,
} from "@/components/itinerary/ItineraryResultView";
import { ApiError, api, formatApiError } from "@/lib/api";
import type { TripExplanationResponse } from "@/types/explanation";
import type { AppliedPreferences } from "@/types/preferences";
import type { SelectedPlace } from "@/types/places";
import type { TripObjective } from "@/types/trips";
import type { WeatherAwareScheduleResponse } from "@/types/weather";

/** Pipeline stages the single weather-aware schedule request performs. */
const PIPELINE_HINTS = [
  "Preference merge & place selection",
  "Route optimization (TSP / heuristics)",
  "Multi-day scheduling & opening hours",
  "Weather suitability & best-time scoring",
  "Explanation & map DTO",
] as const;

export function SchedulePanel({
  selected,
  appliedPreferences,
  destinationLabel,
}: {
  selected: SelectedPlace[];
  appliedPreferences?: AppliedPreferences | null;
  destinationLabel?: string | null;
}) {
  const formRef = useRef<HTMLFormElement>(null);
  const [startDate, setStartDate] = useState("2026-08-15");
  const [endDate, setEndDate] = useState("2026-08-16");
  const [dayStart, setDayStart] = useState("09:00");
  const [dayEnd, setDayEnd] = useState("20:00");
  const [lunchMinutes, setLunchMinutes] = useState(60);
  const [breakMinutes, setBreakMinutes] = useState(20);
  const [maxDailyTravel, setMaxDailyTravel] = useState(240);
  const [preferredHours, setPreferredHours] = useState("10:00-12:00");
  const [avoidedHours, setAvoidedHours] = useState("");
  const [objective, setObjective] = useState<TripObjective>("BALANCED");
  const [interests, setInterests] = useState<string[]>(["HISTORY", "CULTURE"]);
  const [rainSensitivity, setRainSensitivity] = useState<string | null>(null);
  const [heatSensitivity, setHeatSensitivity] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [infeasible, setInfeasible] = useState<{
    message: string;
    details?: unknown;
  } | null>(null);
  const [result, setResult] = useState<WeatherAwareScheduleResponse | null>(null);
  const [explanation, setExplanation] = useState<TripExplanationResponse | null>(
    null,
  );
  const [explainBusy, setExplainBusy] = useState(false);

  useEffect(() => {
    if (!appliedPreferences) return;
    setObjective(appliedPreferences.objective);
    if (appliedPreferences.interests.length > 0) {
      setInterests(appliedPreferences.interests);
    }
    if (appliedPreferences.max_daily_travel_time_minutes != null) {
      setMaxDailyTravel(appliedPreferences.max_daily_travel_time_minutes);
    }
    if (appliedPreferences.preferred_hours.length > 0) {
      setPreferredHours(appliedPreferences.preferred_hours[0] ?? "");
    }
    if (appliedPreferences.avoided_hours.length > 0) {
      setAvoidedHours(appliedPreferences.avoided_hours[0] ?? "");
    }
    setRainSensitivity(appliedPreferences.rain_sensitivity);
    setHeatSensitivity(appliedPreferences.heat_sensitivity);
  }, [appliedPreferences]);

  const buckets = useMemo(() => {
    const must = selected.filter((s) => s.priority === "MUST_VISIT");
    const nice = selected.filter((s) => s.priority === "NICE_TO_HAVE");
    const discovered = selected.filter((s) => s.priority === "DISCOVERED");
    return { must, nice, discovered };
  }, [selected]);

  async function handleSchedule(event: FormEvent) {
    event.preventDefault();
    const hasExplicitPlaces =
      buckets.must.length > 0 ||
      buckets.nice.length > 0 ||
      buckets.discovered.length > 0;
    // Discover-only: destination + interests; demo hub is the trip origin.
    if (!hasExplicitPlaces && interests.length === 0) {
      setError(
        "Add places, or set interests so Demo Mode can discover attractions for you.",
      );
      return;
    }
    setBusy(true);
    setError(null);
    setInfeasible(null);
    setResult(null);
    setExplanation(null);

    try {
      const origin =
        buckets.must[0]?.place.provider_place_id ??
        buckets.nice[0]?.place.provider_place_id ??
        selected[0]?.place.provider_place_id ??
        "demo:chennai:chennai-central";

      const response = await api.weatherAwareSchedule({
        origin,
        must_visit: buckets.must.map((s) => s.place.provider_place_id),
        nice_to_have: buckets.nice.map((s) => s.place.provider_place_id),
        discovered: buckets.discovered.map((s) => s.place.provider_place_id),
        constraints: {
          max_attractions: 8,
          max_budget: 8000,
        },
        objective,
        interests,
        discover_additional: true,
        start_date: startDate,
        end_date: endDate,
        day_start: dayStart,
        day_end: dayEnd,
        meal_duration_minutes: {
          breakfast: 30,
          lunch: lunchMinutes,
          dinner: 60,
        },
        break_duration_minutes: breakMinutes,
        preferred_hours: preferredHours.trim() ? [preferredHours.trim()] : [],
        avoided_hours: avoidedHours.trim() ? [avoidedHours.trim()] : [],
        max_daily_travel_time_minutes: maxDailyTravel,
        max_attractions_per_day: 5,
        rain_sensitivity: rainSensitivity,
        heat_sensitivity: heatSensitivity,
        include_explanation: true,
      });
      setResult(response);
      if (
        response.explanation &&
        typeof response.explanation === "object" &&
        "overview" in response.explanation
      ) {
        setExplanation(response.explanation as TripExplanationResponse);
      }
    } catch (err) {
      if (err instanceof ApiError && (err.status === 409 || err.code === "infeasible_plan")) {
        setInfeasible({
          message: formatApiError(err, "No feasible itinerary"),
          details: err.details,
        });
      } else {
        setError(formatApiError(err, "Unable to generate itinerary"));
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-emerald-300">
            Travel planner
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Map + timeline render the deterministic backend itinerary.
          </p>
        </div>
        {destinationLabel && (
          <p className="text-xs text-slate-400">
            Trip: <span className="text-slate-200">{destinationLabel}</span>
          </p>
        )}
      </div>

      <form
        ref={formRef}
        onSubmit={handleSchedule}
        className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3"
      >
        <label className="text-xs text-slate-400">
          Start date
          <input
            type="date"
            value={startDate}
            onChange={(e) => setStartDate(e.target.value)}
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>
        <label className="text-xs text-slate-400">
          End date
          <input
            type="date"
            value={endDate}
            onChange={(e) => setEndDate(e.target.value)}
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>
        <label className="text-xs text-slate-400">
          Objective
          <select
            value={objective}
            onChange={(e) => setObjective(e.target.value as TripObjective)}
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          >
            <option value="BALANCED">BALANCED</option>
            <option value="MINIMUM_TRAVEL">MINIMUM_TRAVEL</option>
            <option value="MAXIMUM_EXPERIENCES">MAXIMUM_EXPERIENCES</option>
            <option value="BUDGET_FRIENDLY">BUDGET_FRIENDLY</option>
            <option value="RELAXED">RELAXED</option>
          </select>
        </label>
        <label className="text-xs text-slate-400">
          Day start
          <input
            type="time"
            value={dayStart}
            onChange={(e) => setDayStart(e.target.value)}
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>
        <label className="text-xs text-slate-400">
          Day end
          <input
            type="time"
            value={dayEnd}
            onChange={(e) => setDayEnd(e.target.value)}
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>
        <label className="text-xs text-slate-400">
          Lunch (min)
          <input
            type="number"
            min={0}
            value={lunchMinutes}
            onChange={(e) => setLunchMinutes(Number(e.target.value))}
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>
        <label className="text-xs text-slate-400">
          Break (min)
          <input
            type="number"
            min={0}
            value={breakMinutes}
            onChange={(e) => setBreakMinutes(Number(e.target.value))}
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>
        <label className="text-xs text-slate-400">
          Max daily travel (min)
          <input
            type="number"
            min={0}
            value={maxDailyTravel}
            onChange={(e) => setMaxDailyTravel(Number(e.target.value))}
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>
        <label className="text-xs text-slate-400">
          Preferred hours
          <input
            value={preferredHours}
            onChange={(e) => setPreferredHours(e.target.value)}
            placeholder="10:00-12:00"
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>
        <label className="text-xs text-slate-400 sm:col-span-2">
          Avoided hours
          <input
            value={avoidedHours}
            onChange={(e) => setAvoidedHours(e.target.value)}
            placeholder="12:00-16:00 (optional)"
            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>

        <div className="sm:col-span-2 lg:col-span-3">
          <button
            type="submit"
            disabled={busy}
            className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            {busy ? "Planning…" : "Generate Plan"}
          </button>
        </div>
      </form>

      {busy && (
        <div
          className="mt-4 rounded-lg border border-slate-800 bg-slate-950/50 px-4 py-3"
          data-testid="planning-stages"
          aria-live="polite"
        >
          <p className="text-sm text-sky-300">Generating itinerary…</p>
          <p className="mt-1 text-xs text-slate-500">
            One backend request runs selection, routing, scheduling, weather, and
            explanation. Stages below describe that pipeline — not separate API calls.
          </p>
          <ul className="mt-3 space-y-1 text-xs text-slate-500">
            {PIPELINE_HINTS.map((stage) => (
              <li key={stage}>· {stage}</li>
            ))}
          </ul>
        </div>
      )}

      {infeasible && (
        <div className="mt-4">
          <InfeasibleDetails
            message={infeasible.message}
            details={infeasible.details}
          />
        </div>
      )}

      {error && <p className="mt-4 text-sm text-rose-300">{error}</p>}

      <div className="mt-6">
        {result ? (
          <ItineraryResultView
            result={result}
            explanation={explanation}
            destinationLabel={destinationLabel}
            explainBusy={explainBusy}
            onRefreshExplanation={async () => {
              setExplainBusy(true);
              try {
                const exp = await api.explainTrip({ weather_aware: result });
                setExplanation(exp);
              } catch (err) {
                setError(
                  formatApiError(err, "Explanation failed"),
                );
              } finally {
                setExplainBusy(false);
              }
            }}
          />
        ) : (
          !busy && (
            <ItineraryEmptyState
              onFocusForm={() => formRef.current?.scrollIntoView({ behavior: "smooth" })}
            />
          )
        )}
      </div>
    </section>
  );
}
