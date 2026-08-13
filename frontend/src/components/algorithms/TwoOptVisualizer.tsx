import { useMemo } from "react";

import type { MultiStopCompareResultItem } from "@/types/multiStop";

export function TwoOptVisualizer({
  result,
  nnRouteNames,
}: {
  result: MultiStopCompareResultItem | null | undefined;
  nnRouteNames?: string[];
}) {
  const chart = useMemo(() => {
    const history = result?.optimization_history ?? [];
    if (history.length === 0) return null;
    const costs = history.map((h) => h.cost);
    const min = Math.min(...costs);
    const max = Math.max(...costs);
    const w = 360;
    const h = 120;
    const pad = 12;
    const points = history.map((entry, i) => {
      const x =
        history.length === 1
          ? w / 2
          : pad + (i / (history.length - 1)) * (w - pad * 2);
      const y =
        max === min
          ? h / 2
          : pad + ((max - entry.cost) / (max - min)) * (h - pad * 2);
      return `${x},${y}`;
    });
    return { w, h, points: points.join(" "), history };
  }, [result?.optimization_history]);

  if (!result) {
    return <p className="text-sm text-slate-500">No 2-opt result for this run.</p>;
  }

  return (
    <div className="space-y-3" data-testid="two-opt-visualizer">
      {nnRouteNames && nnRouteNames.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2 text-xs">
          <div className="rounded-lg border border-slate-800 p-3">
            <p className="font-medium text-slate-300">Initial (NN)</p>
            <p className="mt-2 text-slate-400">{nnRouteNames.join(" → ")}</p>
          </div>
          <div className="rounded-lg border border-slate-800 p-3">
            <p className="font-medium text-slate-300">Improved (2-opt)</p>
            <p className="mt-2 text-slate-400">{result.route_names.join(" → ")}</p>
          </div>
        </div>
      )}

      {chart ? (
        <>
          <ul className="space-y-1 text-xs text-slate-400">
            {chart.history.map((h) => (
              <li key={h.iteration}>
                Iteration {h.iteration}: {h.cost.toFixed(2)}
              </li>
            ))}
          </ul>
          <svg
            viewBox={`0 0 ${chart.w} ${chart.h}`}
            className="h-28 w-full rounded-lg border border-slate-800 bg-slate-950"
            data-testid="optimization-history-chart"
          >
            <polyline
              fill="none"
              stroke="#38bdf8"
              strokeWidth="2"
              points={chart.points}
            />
          </svg>
        </>
      ) : (
        <p className="text-xs text-amber-200/80">
          Optimization history unavailable for this run.
        </p>
      )}

      <p className="text-xs text-slate-400">
        {result.initial_cost != null && result.final_cost != null
          ? `${result.initial_cost.toFixed(2)} → ${result.final_cost.toFixed(2)}`
          : null}
        {result.improvement_percent != null
          ? ` · ${result.improvement_percent.toFixed(1)}% improvement`
          : ""}
      </p>
    </div>
  );
}
