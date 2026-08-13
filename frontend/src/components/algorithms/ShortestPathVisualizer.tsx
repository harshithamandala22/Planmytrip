import { useEffect, useMemo, useState } from "react";

import { AlgorithmMetrics } from "@/components/algorithms/AlgorithmMetrics";
import { GraphVisualizer } from "@/components/algorithms/GraphVisualizer";
import type { AlgorithmCompareResponse } from "@/types/routes";

export function ShortestPathVisualizer({
  result,
}: {
  result: AlgorithmCompareResponse | null;
}) {
  const [activeAlgo, setActiveAlgo] = useState<"DIJKSTRA" | "ASTAR">("DIJKSTRA");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  const item = useMemo(
    () => result?.results.find((r) => r.algorithm === activeAlgo) ?? null,
    [result, activeAlgo],
  );
  const order = item?.exploration_order ?? [];
  const maxStep = Math.max(0, order.length - 1);

  useEffect(() => {
    setStep(0);
    setPlaying(false);
  }, [activeAlgo, result]);

  useEffect(() => {
    if (!playing || order.length === 0) return;
    const id = window.setInterval(() => {
      setStep((s) => {
        if (s >= maxStep) {
          setPlaying(false);
          return s;
        }
        return s + 1;
      });
    }, 450);
    return () => window.clearInterval(id);
  }, [playing, maxStep, order.length]);

  if (!result) {
    return (
      <p className="text-sm text-slate-500">
        Run Dijkstra, A*, or Compare to visualize exploration.
      </p>
    );
  }

  const dijkstra = result.results.find((r) => r.algorithm === "DIJKSTRA");
  const astar = result.results.find((r) => r.algorithm === "ASTAR");
  const reduction = result.comparison.nodes_explored_reduction_percent;

  return (
    <div className="space-y-4" data-testid="shortest-path-visualizer">
      <div className="flex flex-wrap gap-2">
        {(["DIJKSTRA", "ASTAR"] as const).map((algo) => (
          <button
            key={algo}
            type="button"
            onClick={() => setActiveAlgo(algo)}
            className={`rounded-md px-3 py-1.5 text-xs font-medium ${
              activeAlgo === algo
                ? "bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/40"
                : "bg-slate-900 text-slate-400 ring-1 ring-slate-700"
            }`}
          >
            {algo === "DIJKSTRA" ? "Dijkstra" : "A*"}
          </button>
        ))}
      </div>

      {result.graph && (
        <p className="text-xs text-slate-400">
          Graph · {result.graph.nodes} nodes · {result.graph.edges} edges ·{" "}
          {result.graph.directed ? "Directed" : "Undirected"} · Weight:{" "}
          {result.graph.weight.replace(/_/g, " ")} · Mode: {result.graph.travel_mode}
        </p>
      )}

      <GraphVisualizer
        places={result.places ?? []}
        explorationOrder={order}
        pathIds={item?.path ?? []}
        stepIndex={order.length ? step : null}
      />

      {order.length > 0 ? (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            className="rounded border border-slate-700 px-2 py-1 text-slate-300"
            onClick={() => setStep((s) => Math.max(0, s - 1))}
          >
            Previous
          </button>
          <button
            type="button"
            className="rounded border border-slate-700 px-2 py-1 text-slate-300"
            onClick={() => setStep((s) => Math.min(maxStep, s + 1))}
          >
            Next
          </button>
          <button
            type="button"
            className="rounded border border-slate-700 px-2 py-1 text-slate-300"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <span className="text-slate-500" data-testid="exploration-step">
            Step {order.length ? step + 1 : 0} / {order.length}
            {order[step] ? ` · Current: ${order[step]}` : ""}
          </span>
        </div>
      ) : (
        <p className="text-xs text-amber-200/80">
          Exploration order unavailable for this run (enable include_trace).
        </p>
      )}

      {item && (
        <AlgorithmMetrics
          items={[
            { label: "Cost", value: item.total_weight.toFixed(2) },
            { label: "Nodes explored", value: String(item.nodes_explored) },
            {
              label: "Execution",
              value: `${item.execution_time_ms.toFixed(2)} ms`,
            },
            { label: "Optimal", value: item.found ? "Yes*" : "No path" },
          ]}
        />
      )}

      {dijkstra && astar && (
        <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3 text-sm text-slate-300">
          <p>
            Same optimal cost:{" "}
            {result.comparison.same_optimal_cost ? "✓" : "✗"}
          </p>
          <p className="mt-1">
            Dijkstra explored {dijkstra.nodes_explored} nodes · A* explored{" "}
            {astar.nodes_explored} nodes
            {reduction != null
              ? ` · A* explored ${Math.abs(reduction).toFixed(1)}% ${
                  reduction >= 0 ? "fewer" : "more"
                } nodes`
              : ""}
          </p>
          <p className="mt-2 text-xs text-slate-500">
            *A* is optimal when its heuristic is admissible.
          </p>
        </div>
      )}
    </div>
  );
}
