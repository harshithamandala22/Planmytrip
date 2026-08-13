import { useEffect, useMemo, useState, type FormEvent } from "react";

import { InfeasibleDetails } from "@/components/itinerary/InfeasibleDetails";
import { ApiError, api, formatApiError } from "@/lib/api";
import type { AppliedPreferences } from "@/types/preferences";
import type { SelectedPlace } from "@/types/places";
import type { TripObjective, TripPlanResponse } from "@/types/trips";

const PIPELINE_HINTS = [
  "Candidate ranking & constraints",
  "MUST / NICE / DISCOVERED selection",
  "Multi-stop route optimization",
] as const;

export function TripPlanPanel({
  selected,
  appliedPreferences,
}: {
  selected: SelectedPlace[];
  appliedPreferences?: AppliedPreferences | null;
}) {
  const buckets = useMemo(() => {
    const must = selected.filter((s) => s.priority === "MUST_VISIT");
    const nice = selected.filter((s) => s.priority === "NICE_TO_HAVE");
    const discovered = selected.filter((s) => s.priority === "DISCOVERED");
    return { must, nice, discovered };
  }, [selected]);

  const options = useMemo(() => {
    const byId = new Map<string, SelectedPlace>();
    for (const item of selected) {
      byId.set(item.place.provider_place_id, item);
    }
    return Array.from(byId.values());
  }, [selected]);

  const [origin, setOrigin] = useState("");
  const [destination, setDestination] = useState("");
  const [objective, setObjective] = useState<TripObjective>("BALANCED");
  const [maxAttractions, setMaxAttractions] = useState(6);
  const [maxBudget, setMaxBudget] = useState(5000);
  const [maxTravelMinutes, setMaxTravelMinutes] = useState(180);
  const [interests, setInterests] = useState("HISTORY,CULTURE");
  const [discoverAdditional, setDiscoverAdditional] = useState(true);
  const [result, setResult] = useState<TripPlanResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [infeasible, setInfeasible] = useState<{
    message: string;
    details?: unknown;
  } | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!appliedPreferences) return;
    setObjective(appliedPreferences.objective);
    if (appliedPreferences.interests.length > 0) {
      setInterests(appliedPreferences.interests.join(","));
    }
    if (appliedPreferences.max_attractions != null) {
      setMaxAttractions(appliedPreferences.max_attractions);
    }
    if (appliedPreferences.max_budget != null) {
      setMaxBudget(appliedPreferences.max_budget);
    }
  }, [appliedPreferences]);

  const originValue = options.some((o) => o.place.provider_place_id === origin)
    ? origin
    : (buckets.must[0]?.place.provider_place_id ??
      options[0]?.place.provider_place_id ??
      "");
  const destinationValue = options.some((o) => o.place.provider_place_id === destination)
    ? destination
    : (options[options.length - 1]?.place.provider_place_id ?? "");

  async function handleGenerate(event: FormEvent) {
    event.preventDefault();
    if (!originValue) {
      setError("Add places and choose an origin first.");
      return;
    }
    setBusy(true);
    setError(null);
    setInfeasible(null);
    setResult(null);

    try {
      const response = await api.planTrip({
        origin: originValue,
        must_visit: buckets.must.map((s) => s.place.provider_place_id),
        nice_to_have: buckets.nice.map((s) => s.place.provider_place_id),
        discovered: buckets.discovered.map((s) => s.place.provider_place_id),
        destination: destinationValue || null,
        constraints: {
          max_attractions: maxAttractions,
          max_budget: maxBudget,
          max_total_travel_time_minutes: maxTravelMinutes,
        },
        objective,
        interests: interests
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        tour_type: "OPEN",
        discover_additional: discoverAdditional,
      });
      setResult(response);
      if (!response.feasible) {
        setInfeasible({
          message:
            response.message ?? "No feasible itinerary under current constraints.",
          details: {
            violations: response.violations,
            relaxation_suggestions: response.relaxation_suggestions,
          },
        });
      }
    } catch (err) {
      if (err instanceof ApiError && (err.status === 409 || err.code === "infeasible_plan")) {
        setInfeasible({
          message: formatApiError(err, "No feasible itinerary"),
          details: err.details,
        });
      } else {
        setError(formatApiError(err, "Unable to generate plan"));
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5">
      <div>
        <h2 className="text-sm font-semibold text-slate-200">Generate plan</h2>
        <p className="mt-1 text-xs text-slate-500">
          Select MUST / NICE / DISCOVERED places, then run constraint-aware selection and
          multi-stop route optimization. MUST VISIT places are never silently dropped.
        </p>
      </div>

      <form onSubmit={handleGenerate} className="mt-4 grid gap-3 md:grid-cols-3 lg:grid-cols-6">
        <label className="text-xs text-slate-400">
          Origin
          <select
            value={originValue}
            onChange={(e) => setOrigin(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          >
            {options.length === 0 && <option value="">Add places first</option>}
            {options.map((item) => (
              <option key={item.place.id} value={item.place.provider_place_id}>
                {item.place.name}
              </option>
            ))}
          </select>
        </label>

        <label className="text-xs text-slate-400">
          Destination
          <select
            value={destinationValue}
            onChange={(e) => setDestination(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          >
            {options.map((item) => (
              <option key={item.place.id} value={item.place.provider_place_id}>
                {item.place.name}
              </option>
            ))}
          </select>
        </label>

        <label className="text-xs text-slate-400">
          Objective
          <select
            value={objective}
            onChange={(e) => setObjective(e.target.value as TripObjective)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          >
            <option value="BALANCED">Balanced</option>
            <option value="MINIMUM_TRAVEL">Minimum travel</option>
            <option value="MAXIMUM_EXPERIENCES">Maximum experiences</option>
            <option value="BUDGET_FRIENDLY">Budget friendly</option>
            <option value="RELAXED">Relaxed</option>
          </select>
        </label>

        <label className="text-xs text-slate-400">
          Max attractions
          <input
            type="number"
            min={1}
            value={maxAttractions}
            onChange={(e) => setMaxAttractions(Number(e.target.value))}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>

        <label className="text-xs text-slate-400">
          Max budget
          <input
            type="number"
            min={0}
            value={maxBudget}
            onChange={(e) => setMaxBudget(Number(e.target.value))}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>

        <label className="text-xs text-slate-400">
          Max travel (min)
          <input
            type="number"
            min={0}
            value={maxTravelMinutes}
            onChange={(e) => setMaxTravelMinutes(Number(e.target.value))}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          />
        </label>

        <label className="text-xs text-slate-400 md:col-span-2">
          Interests (comma-separated)
          <input
            value={interests}
            onChange={(e) => setInterests(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            placeholder="HISTORY, CULTURE, FOOD"
          />
        </label>

        <label className="flex items-end gap-2 text-sm text-slate-300 md:col-span-2">
          <input
            type="checkbox"
            checked={discoverAdditional}
            onChange={(e) => setDiscoverAdditional(e.target.checked)}
          />
          Discover additional attractions for me
        </label>

        <div className="flex items-end md:col-span-2">
          <button
            type="submit"
            disabled={busy || options.length < 1}
            className="w-full rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-500 disabled:opacity-50"
          >
            {busy ? "Generating…" : "Generate plan"}
          </button>
        </div>
      </form>

      {busy && (
        <div
          className="mt-4 rounded-lg border border-slate-800 bg-slate-950/50 px-4 py-3"
          aria-live="polite"
        >
          <p className="text-sm text-sky-300">Generating plan…</p>
          <p className="mt-1 text-xs text-slate-500">
            One request runs selection and route optimization on the backend.
          </p>
          <ul className="mt-3 space-y-1 text-xs text-slate-500">
            {PIPELINE_HINTS.map((step) => (
              <li key={step}>· {step}</li>
            ))}
          </ul>
        </div>
      )}

      {infeasible && (
        <div className="mt-3">
          <InfeasibleDetails
            message={infeasible.message}
            details={infeasible.details}
          />
        </div>
      )}

      {error && <p className="mt-3 text-sm text-rose-300">{error}</p>}

      {result && (
        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-brand-400">
              Selected
            </h3>
            {(["MUST_VISIT", "NICE_TO_HAVE", "DISCOVERED"] as const).map((priority) => {
              const items = result.selected_places.filter((p) => p.priority === priority);
              if (items.length === 0) return null;
              return (
                <div key={priority} className="mt-3">
                  <p className="text-xs text-slate-500">{priority.replaceAll("_", " ")}</p>
                  <ul className="mt-1 space-y-1 text-sm text-slate-100">
                    {items.map((item) => (
                      <li key={item.place_id}>• {item.place_name}</li>
                    ))}
                  </ul>
                </div>
              );
            })}
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-400">
              Not selected
            </h3>
            <ul className="mt-3 space-y-3">
              {result.excluded_places.slice(0, 8).map((item) => (
                <li key={item.place_id} className="text-sm">
                  <p className="text-slate-100">{item.place_name}</p>
                  <p className="text-xs text-slate-500">Reason: {item.reason}</p>
                </li>
              ))}
              {result.excluded_places.length === 0 && (
                <li className="text-xs text-slate-600">No optional places excluded.</li>
              )}
            </ul>
          </div>

          {result.route && result.route.feasible && (
            <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4 lg:col-span-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-brand-400">
                Optimized route · {result.route.algorithm}
              </h3>
              <ol className="mt-3 space-y-1 text-sm text-slate-100">
                {result.route.route_names.map((name, index) => (
                  <li key={`${name}-${index}`}>
                    {index + 1}. {name}
                    {index < result.route!.route_names.length - 1 && (
                      <div className="pl-4 text-slate-500">↓</div>
                    )}
                  </li>
                ))}
              </ol>
              <p className="mt-3 text-xs text-slate-500">
                Travel {Math.round(result.route.total_travel_time_minutes)} min · Distance{" "}
                {result.route.total_distance_km.toFixed(2)} km · Budget used{" "}
                {result.constraints.budget?.used ?? "—"}
              </p>
            </div>
          )}

          {result.relaxation_suggestions.length > 0 && (
            <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-4 text-sm text-amber-100 lg:col-span-2">
              <p className="text-xs font-semibold uppercase tracking-wider text-amber-300">
                Relaxation suggestions
              </p>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-xs">
                {result.relaxation_suggestions.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
