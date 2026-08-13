import type { MultiStopCompareResultItem } from "@/types/multiStop";

export function TspVisualizer({
  result,
}: {
  result: MultiStopCompareResultItem | null | undefined;
}) {
  if (!result) {
    return (
      <p className="text-sm text-slate-500">
        DP Bitmask did not run for this problem (see selection threshold).
      </p>
    );
  }

  const n = typeof result.metadata?.n === "number" ? result.metadata.n : null;
  const tableCells =
    typeof result.metadata?.table_cells === "number"
      ? result.metadata.table_cells
      : null;

  return (
    <div className="space-y-3" data-testid="tsp-visualizer">
      <p className="text-sm text-slate-300">
        The DP state represents the minimum cost of visiting a subset of
        locations and ending at a specific location. Larger subsets are built
        from smaller ones until all required stops are visited. The final route
        is reconstructed with parent pointers.
      </p>
      <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-3 font-mono text-xs text-slate-300">
        <p>dp[mask][i] = min cost to visit subset mask ending at i</p>
        {n != null && <p className="mt-1">Intermediate stops N = {n}</p>}
        {tableCells != null && <p>Table cells (n · 2^n): {tableCells}</p>}
        {result.dp_states != null && (
          <p data-testid="dp-states-filled">DP states filled: {result.dp_states}</p>
        )}
        <p>Final cost: {result.feasible ? result.total_weight.toFixed(2) : "—"}</p>
        <p>Optimal: {result.optimal ? "Yes" : "No"}</p>
      </div>
      <ol className="space-y-1 text-sm text-slate-200">
        {result.route_names.map((name, idx) => (
          <li key={`${name}-${idx}`} className="flex items-center gap-2">
            {idx > 0 && <span className="text-slate-600">↓</span>}
            <span>
              {idx === 0
                ? "Start"
                : idx === result.route_names.length - 1
                  ? "End"
                  : `${idx}`}{" "}
              · {name}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}
