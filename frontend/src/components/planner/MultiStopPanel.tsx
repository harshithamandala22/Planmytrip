import { useMemo, useState, type FormEvent } from "react";

import { api, formatApiError } from "@/lib/api";
import type {
  MultiStopAlgorithm,
  MultiStopOptimizeResponse,
  TourType,
} from "@/types/multiStop";
import type { SelectedPlace } from "@/types/places";
import type { WeightType } from "@/types/routes";

export function MultiStopPanel({ selected }: { selected: SelectedPlace[] }) {
  const options = useMemo(() => {
    const byId = new Map<string, SelectedPlace>();
    for (const item of selected) {
      byId.set(item.place.provider_place_id, item);
    }
    return Array.from(byId.values());
  }, [selected]);

  const [origin, setOrigin] = useState("");
  const [destination, setDestination] = useState("");
  const [weight, setWeight] = useState<WeightType>("TRAVEL_TIME");
  const [algorithm, setAlgorithm] = useState<MultiStopAlgorithm>("AUTO");
  const [tourType, setTourType] = useState<TourType>("OPEN");
  const [result, setResult] = useState<MultiStopOptimizeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const originValue = options.some((o) => o.place.provider_place_id === origin)
    ? origin
    : (options[0]?.place.provider_place_id ?? "");
  const destinationValue = options.some((o) => o.place.provider_place_id === destination)
    ? destination
    : (options[options.length - 1]?.place.provider_place_id ?? "");

  async function handleRun(event: FormEvent) {
    event.preventDefault();
    if (!originValue) {
      setError("Select an origin from your places.");
      return;
    }
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const stops = options
        .map((item) => item.place.provider_place_id)
        .filter(
          (id) =>
            id !== originValue &&
            (tourType === "CLOSED" || id !== destinationValue),
        );
      const response = await api.optimizeMultiStop({
        origin: originValue,
        stops,
        destination: tourType === "OPEN" ? destinationValue : null,
        weight,
        algorithm,
        tour_type: tourType,
      });
      setResult(response);
      if (!response.feasible) {
        setError(response.reason ?? response.message ?? "Route is infeasible.");
      }
    } catch (err) {
      setError(formatApiError(err, "Multi-stop optimization failed"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5">
      <div>
        <h2 className="text-sm font-semibold text-slate-200">5. Multi-stop route optimization</h2>
        <p className="mt-1 text-xs text-slate-500">
          Order selected places with exact DP+Bitmask TSP (small N) or Nearest Neighbor + 2-opt.
          This is tour ordering — not a single A→B shortest path.
        </p>
      </div>

      <form onSubmit={handleRun} className="mt-4 grid gap-3 md:grid-cols-3 lg:grid-cols-6">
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
          Destination {tourType === "CLOSED" ? "(closed → origin)" : ""}
          <select
            value={destinationValue}
            onChange={(e) => setDestination(e.target.value)}
            disabled={tourType === "CLOSED"}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 disabled:opacity-50"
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
            value={weight}
            onChange={(e) => setWeight(e.target.value as WeightType)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          >
            <option value="TRAVEL_TIME">Travel time</option>
            <option value="DISTANCE">Distance</option>
            <option value="COST">Cost</option>
          </select>
        </label>

        <label className="text-xs text-slate-400">
          Tour type
          <select
            value={tourType}
            onChange={(e) => setTourType(e.target.value as TourType)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          >
            <option value="OPEN">Open</option>
            <option value="CLOSED">Closed</option>
          </select>
        </label>

        <label className="text-xs text-slate-400">
          Algorithm
          <select
            value={algorithm}
            onChange={(e) => setAlgorithm(e.target.value as MultiStopAlgorithm)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
          >
            <option value="AUTO">Auto</option>
            <option value="DP_BITMASK">DP Bitmask</option>
            <option value="NEAREST_NEIGHBOR">Nearest Neighbor</option>
            <option value="NEAREST_NEIGHBOR_2OPT">Nearest Neighbor + 2-opt</option>
          </select>
        </label>

        <div className="flex items-end">
          <button
            type="submit"
            disabled={busy || options.length < 1}
            className="w-full rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-500 disabled:opacity-50"
          >
            {busy ? "Optimizing…" : "Optimize route"}
          </button>
        </div>
      </form>

      {error && <p className="mt-3 text-sm text-rose-300">{error}</p>}

      {result && result.feasible && (
        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4">
            <p className="text-xs font-semibold uppercase tracking-wider text-brand-400">
              {result.algorithm}
              {result.optimal ? " · Optimal" : " · Heuristic"}
            </p>
            {result.selection_reason && (
              <p className="mt-2 text-xs text-slate-500">{result.selection_reason}</p>
            )}
            <ol className="mt-4 space-y-1">
              {result.route_names.map((name, index) => (
                <li key={`${name}-${index}`} className="text-sm text-slate-100">
                  <span className="text-slate-500">{index + 1}. </span>
                  {name}
                  {index < result.route_names.length - 1 && (
                    <div className="pl-4 text-slate-500">↓</div>
                  )}
                </li>
              ))}
            </ol>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4 text-sm text-slate-300">
            <dl className="grid grid-cols-2 gap-3">
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Distance</dt>
                <dd className="mt-1 text-white">{result.total_distance_km.toFixed(2)} km</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Travel time</dt>
                <dd className="mt-1 text-white">
                  {Math.round(result.total_travel_time_minutes)} min
                </dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Cost</dt>
                <dd className="mt-1 text-white">{result.total_cost.toFixed(2)}</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Execution</dt>
                <dd className="mt-1 text-white">{result.execution_time_ms.toFixed(3)} ms</dd>
              </div>
              {result.dp_states != null && (
                <div>
                  <dt className="text-xs uppercase tracking-wide text-slate-500">DP states</dt>
                  <dd className="mt-1 text-white">{result.dp_states}</dd>
                </div>
              )}
              {result.improvement_percent != null && (
                <div>
                  <dt className="text-xs uppercase tracking-wide text-slate-500">2-opt improvement</dt>
                  <dd className="mt-1 text-white">{result.improvement_percent.toFixed(1)}%</dd>
                </div>
              )}
            </dl>
          </div>
        </div>
      )}
    </section>
  );
}
