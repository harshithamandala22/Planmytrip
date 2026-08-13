import { useEffect, useMemo, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";

import { AlgorithmDecisionTree } from "@/components/algorithms/AlgorithmDecisionTree";
import { AlgorithmOverview } from "@/components/algorithms/AlgorithmOverview";
import { ComplexityChart } from "@/components/algorithms/ComplexityChart";
import { MultiStopComparison } from "@/components/algorithms/MultiStopComparison";
import { NearestNeighborVisualizer } from "@/components/algorithms/NearestNeighborVisualizer";
import { ShortestPathVisualizer } from "@/components/algorithms/ShortestPathVisualizer";
import { TspVisualizer } from "@/components/algorithms/TspVisualizer";
import { TwoOptVisualizer } from "@/components/algorithms/TwoOptVisualizer";
import { api, formatApiError } from "@/lib/api";
import type { AlgorithmCatalogResponse, ConstructionStep } from "@/types/algorithms";
import type { MultiStopCompareResponse, TourType } from "@/types/multiStop";
import type { AlgorithmCompareResponse, WeightType } from "@/types/routes";

const DEMO_PLACES = [
  { id: "demo:chennai:kapaleeshwarar-temple", name: "Kapaleeshwarar Temple" },
  { id: "demo:chennai:san-thome-basilica", name: "San Thome Basilica" },
  { id: "demo:chennai:marina-beach", name: "Marina Beach" },
  { id: "demo:chennai:fort-st-george", name: "Fort St. George" },
  { id: "demo:chennai:government-museum", name: "Government Museum" },
  { id: "demo:chennai:guindy-national-park", name: "Guindy National Park" },
  { id: "demo:chennai:valluvar-kottam", name: "Valluvar Kottam" },
  { id: "demo:chennai:elliot-beach", name: "Elliot Beach" },
];

export function AlgorithmComparisonPage() {
  const [params] = useSearchParams();
  const [catalog, setCatalog] = useState<AlgorithmCatalogResponse | null>(null);
  const [selected, setSelected] = useState<string[]>(
    DEMO_PLACES.slice(0, 5).map((p) => p.id),
  );
  const [origin, setOrigin] = useState(DEMO_PLACES[0].id);
  const [destination, setDestination] = useState(DEMO_PLACES[4].id);
  const [weight, setWeight] = useState<WeightType>("TRAVEL_TIME");
  const [tourType, setTourType] = useState<TourType>("OPEN");
  const [highlightN, setHighlightN] = useState(8);
  const [shortest, setShortest] = useState<AlgorithmCompareResponse | null>(null);
  const [multi, setMulti] = useState<MultiStopCompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const seededAlgo = params.get("algorithm");

  useEffect(() => {
    api
      .algorithmCatalog()
      .then((c) => {
        setCatalog(c);
        setHighlightN(Math.min(8, c.tsp_bitmask_max_n));
      })
      .catch(() => setCatalog(null));
  }, []);

  const threshold = catalog?.tsp_bitmask_max_n ?? 12;
  const intermediateCount = useMemo(() => {
    return selected.filter(
      (id) => id !== origin && (tourType === "CLOSED" || id !== destination),
    ).length;
  }, [selected, origin, destination, tourType]);

  function togglePlace(id: string) {
    setSelected((current) =>
      current.includes(id) ? current.filter((x) => x !== id) : [...current, id],
    );
  }

  async function runShortest(mode: "DIJKSTRA" | "ASTAR" | "COMPARE") {
    setBusy(mode);
    setError(null);
    try {
      const response = await api.compareAlgorithms({
        origin,
        destination,
        weight,
        place_ids: selected,
        include_trace: true,
      });
      setShortest(response);
      if (mode !== "COMPARE") {
        // Keep both results from compare; visualizer lets user pick algo.
      }
    } catch (err) {
      setError(formatApiError(err, "Shortest-path run failed"));
    } finally {
      setBusy(null);
    }
  }

  async function runMulti(event?: FormEvent) {
    event?.preventDefault();
    if (selected.length < 2) {
      setError("Select at least two places for multi-stop comparison.");
      return;
    }
    if (intermediateCount > threshold) {
      // Still allowed — backend skips DP safely — but surface guidance.
    }
    setBusy("MULTI");
    setError(null);
    try {
      const stops = selected.filter(
        (id) => id !== origin && (tourType === "CLOSED" || id !== destination),
      );
      const response = await api.compareMultiStop({
        origin,
        stops,
        destination: tourType === "OPEN" ? destination : null,
        weight,
        tour_type: tourType,
        include_trace: true,
      });
      setMulti(response);
    } catch (err) {
      setError(formatApiError(err, "Multi-stop comparison failed"));
    } finally {
      setBusy(null);
    }
  }

  const nn = multi?.results.find((r) => r.algorithm === "NEAREST_NEIGHBOR");
  const nn2 = multi?.results.find((r) => r.algorithm === "NEAREST_NEIGHBOR_2OPT");
  const dp = multi?.results.find((r) => r.algorithm === "DP_BITMASK");

  return (
    <section className="mx-auto max-w-7xl space-y-12 px-8 py-10">
      <header className="max-w-3xl">
        <p className="text-xs uppercase tracking-[0.2em] text-brand-400">
          Algorithm Insights
        </p>
        <h1 className="mt-2 text-3xl font-semibold text-slate-50">
          Algorithm Insights
        </h1>
        <p className="mt-3 text-sm text-slate-400">
          Explore how the travel optimizer turns locations into graphs, finds
          routes, and optimizes multi-stop itineraries.
        </p>
        {seededAlgo && (
          <p className="mt-2 text-xs text-emerald-300/90">
            Linked from itinerary · algorithm hint: {seededAlgo}
          </p>
        )}
      </header>

      <AlgorithmOverview catalog={catalog} />

      <form
        onSubmit={runMulti}
        className="grid gap-6 rounded-xl border border-slate-800 bg-slate-900/40 p-5 lg:grid-cols-[1.1fr_1fr]"
        data-testid="algorithm-playground"
      >
        <div>
          <h2 className="text-sm font-semibold text-slate-200">Playground</h2>
          <ul className="mt-3 space-y-2">
            {DEMO_PLACES.map((place) => (
              <li key={place.id}>
                <label className="flex items-center gap-2 text-sm text-slate-300">
                  <input
                    type="checkbox"
                    checked={selected.includes(place.id)}
                    onChange={() => togglePlace(place.id)}
                  />
                  {place.name}
                </label>
              </li>
            ))}
          </ul>
          <p className="mt-2 text-xs text-slate-500">
            Intermediate stops N ≈ {intermediateCount} · exact DP threshold{" "}
            {threshold}
          </p>
          {intermediateCount > threshold && (
            <p className="mt-2 text-xs text-amber-200/90">
              Exact TSP DP is disabled for this problem size. The configured
              threshold is {threshold}. Use Nearest Neighbor + 2-opt.
            </p>
          )}
        </div>
        <div className="grid gap-3">
          <label className="text-xs text-slate-400">
            Start
            <select
              value={origin}
              onChange={(e) => setOrigin(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm"
            >
              {DEMO_PLACES.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <label className="text-xs text-slate-400">
            End
            <select
              value={destination}
              onChange={(e) => setDestination(e.target.value)}
              disabled={tourType === "CLOSED"}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm disabled:opacity-50"
            >
              {DEMO_PLACES.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <fieldset className="text-xs text-slate-400">
            <legend>Optimize by</legend>
            <div className="mt-2 flex flex-wrap gap-3">
              {(
                [
                  ["DISTANCE", "Distance"],
                  ["TRAVEL_TIME", "Travel Time"],
                  ["COST", "Cost"],
                ] as const
              ).map(([value, label]) => (
                <label key={value} className="flex items-center gap-1.5 text-slate-300">
                  <input
                    type="radio"
                    name="weight"
                    checked={weight === value}
                    onChange={() => setWeight(value)}
                  />
                  {label}
                </label>
              ))}
            </div>
          </fieldset>
          <label className="text-xs text-slate-400">
            Tour type
            <select
              value={tourType}
              onChange={(e) => setTourType(e.target.value as TourType)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm"
            >
              <option value="OPEN">Open</option>
              <option value="CLOSED">Closed</option>
            </select>
          </label>
          <div className="flex flex-wrap gap-2 pt-1">
            <button
              type="button"
              disabled={!!busy}
              onClick={() => runShortest("DIJKSTRA")}
              className="rounded-md bg-slate-800 px-3 py-2 text-xs text-slate-100 hover:bg-slate-700 disabled:opacity-50"
            >
              Run Dijkstra
            </button>
            <button
              type="button"
              disabled={!!busy}
              onClick={() => runShortest("ASTAR")}
              className="rounded-md bg-slate-800 px-3 py-2 text-xs text-slate-100 hover:bg-slate-700 disabled:opacity-50"
            >
              Run A*
            </button>
            <button
              type="button"
              disabled={!!busy}
              onClick={() => runShortest("COMPARE")}
              className="rounded-md bg-sky-700 px-3 py-2 text-xs text-white hover:bg-sky-600 disabled:opacity-50"
            >
              Compare shortest path
            </button>
            <button
              type="submit"
              disabled={!!busy}
              className="rounded-md bg-emerald-600 px-3 py-2 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {busy === "MULTI" ? "Comparing…" : "Compare Algorithms"}
            </button>
          </div>
        </div>
      </form>

      {error && <p className="text-sm text-rose-300">{error}</p>}

      <section>
        <h2 className="text-lg font-semibold text-slate-100">
          Shortest Path Comparison
        </h2>
        <p className="mt-1 text-sm text-slate-500">
          Real Dijkstra vs A* executions on the same demo graph.
        </p>
        <div className="mt-4">
          <ShortestPathVisualizer result={shortest} />
        </div>
      </section>

      <section>
        <h2 className="text-lg font-semibold text-slate-100">
          Multi-Stop Optimization Comparison
        </h2>
        <div className="mt-4">
          <MultiStopComparison result={multi} />
        </div>
      </section>

      <section>
        <h2 className="text-lg font-semibold text-slate-100">
          Algorithm Visualization
        </h2>
        <div className="mt-4 grid gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 p-4">
            <h3 className="text-sm font-semibold text-slate-200">TSP DP</h3>
            <div className="mt-3">
              <TspVisualizer result={dp} />
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 p-4">
            <h3 className="text-sm font-semibold text-slate-200">
              Nearest Neighbor
            </h3>
            <div className="mt-3">
              <NearestNeighborVisualizer
                steps={(nn?.construction_steps ?? []) as ConstructionStep[]}
                routeNames={nn?.route_names ?? []}
              />
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 p-4 lg:col-span-2">
            <h3 className="text-sm font-semibold text-slate-200">2-opt</h3>
            <div className="mt-3">
              <TwoOptVisualizer
                result={nn2}
                nnRouteNames={nn?.route_names}
              />
            </div>
          </div>
        </div>
      </section>

      <ComplexityChart
        catalog={catalog}
        highlightN={highlightN}
        onSelectN={setHighlightN}
      />

      <AlgorithmDecisionTree
        threshold={threshold}
        selection={multi?.selection}
      />
    </section>
  );
}
