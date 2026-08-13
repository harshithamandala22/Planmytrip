import { useMemo, useState, type FormEvent } from "react";

import { api, formatApiError } from "@/lib/api";
import type { SelectedPlace } from "@/types/places";
import type {
  AlgorithmCompareResponse,
  AlgorithmMode,
  ShortestPathResponse,
  WeightType,
} from "@/types/routes";

export function ShortestPathPanel({ selected }: { selected: SelectedPlace[] }) {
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
  const [algorithmMode, setAlgorithmMode] = useState<AlgorithmMode>("DIJKSTRA");
  const [result, setResult] = useState<ShortestPathResponse | null>(null);
  const [comparison, setComparison] = useState<AlgorithmCompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const originValue = options.some((o) => o.place.provider_place_id === origin)
    ? origin
    : (options[0]?.place.provider_place_id ?? "");
  const destinationValue = options.some((o) => o.place.provider_place_id === destination)
    ? destination
    : (options[1]?.place.provider_place_id ?? options[0]?.place.provider_place_id ?? "");

  async function handleRun(event: FormEvent) {
    event.preventDefault();
    if (!originValue || !destinationValue) {
      setError("Select at least two places, then choose origin and destination.");
      return;
    }
    setBusy(true);
    setError(null);
    setResult(null);
    setComparison(null);
    try {
      const placeIds = options.map((item) => item.place.provider_place_id);
      if (algorithmMode === "COMPARE") {
        const response = await api.compareAlgorithms({
          origin: originValue,
          destination: destinationValue,
          weight,
          place_ids: placeIds,
        });
        setComparison(response);
        if (!response.results.every((item) => item.found)) {
          setError(
            response.results.find((item) => !item.found)?.message ?? "No path found.",
          );
        }
      } else {
        const response = await api.shortestPath({
          origin: originValue,
          destination: destinationValue,
          weight,
          algorithm: algorithmMode,
          place_ids: placeIds,
        });
        setResult(response);
        if (!response.found) {
          setError(response.message ?? "No path found.");
        }
      }
    } catch (err) {
      setResult(null);
      setComparison(null);
      setError(formatApiError(err, "Shortest-path request failed"));
    } finally {
      setBusy(false);
    }
  }

  const runLabel =
    algorithmMode === "COMPARE"
      ? "Compare algorithms"
      : algorithmMode === "ASTAR"
        ? "Run A*"
        : "Run Dijkstra";

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h2 className="text-sm font-semibold text-slate-200">4. Shortest path</h2>
          <p className="mt-1 text-xs text-slate-500">
            Own Dijkstra and A* implementations over the travel graph. In demo mode, times
            and distances are synthetic; with live routing they come from Google Routes.
          </p>
        </div>
      </div>

      <form onSubmit={handleRun} className="mt-4 grid gap-3 md:grid-cols-5">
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
            {options.length === 0 && <option value="">Add places first</option>}
            {options.map((item) => (
              <option key={item.place.id} value={item.place.provider_place_id}>
                {item.place.name}
              </option>
            ))}
          </select>
        </label>

        <label className="text-xs text-slate-400">
          Optimize for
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

        <fieldset className="text-xs text-slate-400">
          <legend className="mb-1">Algorithm</legend>
          <div className="flex flex-col gap-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100">
            {(
              [
                ["DIJKSTRA", "Dijkstra"],
                ["ASTAR", "A*"],
                ["COMPARE", "Compare"],
              ] as const
            ).map(([value, label]) => (
              <label key={value} className="flex items-center gap-2">
                <input
                  type="radio"
                  name="algorithm"
                  value={value}
                  checked={algorithmMode === value}
                  onChange={() => setAlgorithmMode(value)}
                />
                {label}
              </label>
            ))}
          </div>
        </fieldset>

        <div className="flex items-end">
          <button
            type="submit"
            disabled={busy || options.length < 1}
            className="w-full rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-500 disabled:opacity-50"
          >
            {busy ? "Running…" : runLabel}
          </button>
        </div>
      </form>

      {error && <p className="mt-3 text-sm text-rose-300">{error}</p>}

      {result && result.found && <SingleResultView result={result} />}

      {comparison && <ComparisonView comparison={comparison} />}
    </section>
  );
}

function SingleResultView({ result }: { result: ShortestPathResponse }) {
  return (
    <div className="mt-5 grid gap-4 lg:grid-cols-2">
      <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4">
        <p className="text-xs font-semibold uppercase tracking-wider text-brand-400">
          {result.algorithm}
        </p>
        <p className="mt-3 text-sm text-slate-300">
          Origin: <span className="text-white">{result.path_names[0]}</span>
        </p>
        <p className="mt-1 text-sm text-slate-300">
          Destination:{" "}
          <span className="text-white">
            {result.path_names[result.path_names.length - 1]}
          </span>
        </p>
        <ol className="mt-4 space-y-1">
          {result.path_names.map((name, index) => (
            <li key={`${name}-${index}`} className="text-sm text-slate-100">
              {name}
              {index < result.path_names.length - 1 && (
                <div className="pl-2 text-slate-500">↓</div>
              )}
            </li>
          ))}
        </ol>
      </div>

      <MetricsCard
        distanceKm={result.total_distance_km}
        travelMinutes={result.total_travel_time_minutes}
        cost={result.total_cost}
        nodesExplored={result.nodes_explored}
        executionMs={result.execution_time_ms}
        weight={result.weight_type}
        footnote={
          result.algorithm === "ASTAR"
            ? "A* uses an admissible geographic / travel-time heuristic to guide search toward the goal while preserving optimality."
            : "Dijkstra explores by repeatedly selecting the currently cheapest unvisited node and relaxing its outgoing edges."
        }
      />
    </div>
  );
}

function ComparisonView({ comparison }: { comparison: AlgorithmCompareResponse }) {
  const dijkstra = comparison.results.find((item) => item.algorithm === "DIJKSTRA");
  const astar = comparison.results.find((item) => item.algorithm === "ASTAR");
  const fewerNodes =
    dijkstra && astar
      ? astar.nodes_explored < dijkstra.nodes_explored
        ? "A*"
        : dijkstra.nodes_explored < astar.nodes_explored
          ? "Dijkstra"
          : null
      : null;

  return (
    <div className="mt-5 space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        {comparison.results.map((item) => (
          <div
            key={item.algorithm}
            className="rounded-lg border border-slate-800 bg-slate-950/50 p-4 text-sm text-slate-300"
          >
            <p className="text-xs font-semibold uppercase tracking-wider text-brand-400">
              {item.algorithm}
            </p>
            <dl className="mt-3 grid grid-cols-2 gap-3">
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Distance</dt>
                <dd className="mt-1 text-white">{item.total_distance_km.toFixed(2)} km</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Travel time</dt>
                <dd className="mt-1 text-white">
                  {Math.round(item.total_travel_time_minutes)} min
                </dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">
                  Nodes explored
                </dt>
                <dd className="mt-1 text-white">{item.nodes_explored}</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-slate-500">Execution</dt>
                <dd className="mt-1 text-white">{item.execution_time_ms.toFixed(3)} ms</dd>
              </div>
            </dl>
            {item.found && item.path_names.length > 0 && (
              <ol className="mt-4 space-y-1 border-t border-slate-800 pt-3">
                {item.path_names.map((name, index) => (
                  <li key={`${item.algorithm}-${name}-${index}`} className="text-sm text-slate-100">
                    {name}
                    {index < item.path_names.length - 1 && (
                      <div className="pl-2 text-slate-500">↓</div>
                    )}
                  </li>
                ))}
              </ol>
            )}
          </div>
        ))}
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4 text-sm text-slate-300">
        {comparison.comparison.same_optimal_cost ? (
          <p>Both algorithms found the same optimal route.</p>
        ) : (
          <p>Optimal costs differ — inspect the graph weights and heuristic settings.</p>
        )}
        {fewerNodes && (
          <p className="mt-2">
            {fewerNodes} explored fewer nodes
            {comparison.comparison.nodes_explored_difference > 0
              ? ` (difference: ${comparison.comparison.nodes_explored_difference}).`
              : "."}
          </p>
        )}
        {!fewerNodes && comparison.comparison.nodes_explored_difference === 0 && (
          <p className="mt-2">Both algorithms explored the same number of nodes.</p>
        )}
      </div>
    </div>
  );
}

function MetricsCard({
  distanceKm,
  travelMinutes,
  cost,
  nodesExplored,
  executionMs,
  weight,
  footnote,
}: {
  distanceKm: number;
  travelMinutes: number;
  cost: number;
  nodesExplored: number;
  executionMs: number;
  weight: WeightType;
  footnote: string;
}) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4 text-sm text-slate-300">
      <dl className="grid grid-cols-2 gap-3">
        <div>
          <dt className="text-xs uppercase tracking-wide text-slate-500">Distance</dt>
          <dd className="mt-1 text-white">{distanceKm.toFixed(2)} km</dd>
        </div>
        <div>
          <dt className="text-xs uppercase tracking-wide text-slate-500">Travel time</dt>
          <dd className="mt-1 text-white">{Math.round(travelMinutes)} min</dd>
        </div>
        <div>
          <dt className="text-xs uppercase tracking-wide text-slate-500">Cost (demo)</dt>
          <dd className="mt-1 text-white">{cost.toFixed(2)}</dd>
        </div>
        <div>
          <dt className="text-xs uppercase tracking-wide text-slate-500">Nodes explored</dt>
          <dd className="mt-1 text-white">{nodesExplored}</dd>
        </div>
        <div>
          <dt className="text-xs uppercase tracking-wide text-slate-500">Execution</dt>
          <dd className="mt-1 text-white">{executionMs.toFixed(3)} ms</dd>
        </div>
        <div>
          <dt className="text-xs uppercase tracking-wide text-slate-500">Weight</dt>
          <dd className="mt-1 text-white">{weight}</dd>
        </div>
      </dl>
      <div className="mt-5 border-t border-slate-800 pt-4 text-xs leading-relaxed text-slate-500">
        <p>{footnote}</p>
        <p className="mt-2 font-mono text-slate-400">
          Time: O((V + E) log V) · Space: O(V + E)
        </p>
      </div>
    </div>
  );
}
