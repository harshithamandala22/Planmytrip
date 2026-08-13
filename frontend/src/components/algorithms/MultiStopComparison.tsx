import type { MultiStopCompareResponse } from "@/types/multiStop";

function fmt(n: number | null | undefined, digits = 1): string {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toFixed(digits);
}

export function MultiStopComparison({
  result,
}: {
  result: MultiStopCompareResponse | null;
}) {
  if (!result) {
    return (
      <p className="text-sm text-slate-500">
        Configure a multi-stop experiment and run Compare Algorithms.
      </p>
    );
  }

  const dp = result.results.find((r) => r.algorithm === "DP_BITMASK");
  const nn = result.results.find((r) => r.algorithm === "NEAREST_NEIGHBOR");
  const nn2 = result.results.find((r) => r.algorithm === "NEAREST_NEIGHBOR_2OPT");

  return (
    <div className="space-y-4" data-testid="multi-stop-comparison">
      <div className="overflow-x-auto rounded-xl border border-slate-800">
        <table className="min-w-full text-left text-sm">
          <thead className="bg-slate-950/80 text-xs uppercase tracking-wider text-slate-500">
            <tr>
              <th className="px-3 py-2">Algorithm</th>
              <th className="px-3 py-2">Route cost</th>
              <th className="px-3 py-2">Time</th>
              <th className="px-3 py-2">Optimal</th>
              <th className="px-3 py-2">Extra</th>
            </tr>
          </thead>
          <tbody>
            {result.results.map((row) => (
              <tr
                key={row.algorithm}
                className="border-t border-slate-800 text-slate-200"
                data-testid={`multi-row-${row.algorithm}`}
              >
                <td className="px-3 py-2 font-medium">
                  {row.algorithm.replace(/_/g, " ")}
                </td>
                <td className="px-3 py-2">
                  {row.feasible ? fmt(row.total_weight, 2) : "infeasible"}
                </td>
                <td className="px-3 py-2">{fmt(row.execution_time_ms, 2)} ms</td>
                <td className="px-3 py-2">
                  {row.optimal || row.optimality_verified ? "✓" : "✗"}
                </td>
                <td className="px-3 py-2 text-xs text-slate-400">
                  {row.dp_states != null ? `${row.dp_states} DP states` : ""}
                  {row.improvement_percent != null
                    ? `${row.improvement_percent.toFixed(1)}% improved`
                    : ""}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {result.skipped.length > 0 && (
        <ul className="space-y-1 text-xs text-amber-200/90">
          {result.skipped.map((s) => (
            <li key={s.algorithm}>
              {s.algorithm}: {s.reason}
            </li>
          ))}
        </ul>
      )}

      {(dp || nn || nn2) && (
        <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3 text-sm text-slate-300">
          <p className="font-medium text-slate-100">Route quality</p>
          {dp?.feasible && (
            <p className="mt-1">Optimal route: {fmt(dp.total_weight, 2)}</p>
          )}
          {nn?.feasible && (
            <p>Nearest Neighbor: {fmt(nn.total_weight, 2)}</p>
          )}
          {nn2?.feasible && (
            <p>
              2-opt: {fmt(nn2.total_weight, 2)}
              {nn2.improvement_percent != null
                ? ` · improvement ${nn2.improvement_percent.toFixed(1)}%`
                : ""}
            </p>
          )}
          <p className="mt-2 text-xs text-slate-500">
            2-opt is local search — it does not claim a global optimum.
          </p>
        </div>
      )}

      {result.best_feasible_algorithm && (
        <p className="text-xs text-slate-400">
          Best measured cost: {result.best_feasible_algorithm.replace(/_/g, " ")}
        </p>
      )}
    </div>
  );
}
