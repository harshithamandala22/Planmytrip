import type { AlgorithmCatalogResponse } from "@/types/algorithms";

export function ComplexityChart({
  catalog,
  highlightN,
  onSelectN,
}: {
  catalog: AlgorithmCatalogResponse | null;
  highlightN: number;
  onSelectN: (n: number) => void;
}) {
  if (!catalog) return null;
  const max = Math.max(...catalog.dp_growth.map((r) => r.table_cells), 1);

  return (
    <section data-testid="complexity-explorer">
      <h2 className="text-lg font-semibold text-slate-100">Complexity</h2>
      <div className="mt-3 overflow-x-auto rounded-xl border border-slate-800">
        <table className="min-w-full text-left text-sm">
          <thead className="bg-slate-950/80 text-xs uppercase tracking-wider text-slate-500">
            <tr>
              <th className="px-3 py-2">Algorithm</th>
              <th className="px-3 py-2">Problem</th>
              <th className="px-3 py-2">Optimal?</th>
              <th className="px-3 py-2">Complexity</th>
              <th className="px-3 py-2">Typical use</th>
            </tr>
          </thead>
          <tbody>
            {catalog.algorithms.map((a) => (
              <tr key={a.id} className="border-t border-slate-800 text-slate-200">
                <td className="px-3 py-2">{a.name}</td>
                <td className="px-3 py-2">{a.problem}</td>
                <td className="px-3 py-2">
                  {a.optimal === true ? "Yes" : a.optimal === false ? "No" : "Yes*"}
                </td>
                <td className="px-3 py-2 font-mono text-xs text-sky-300/90">
                  {a.complexity}
                </td>
                <td className="px-3 py-2 text-xs text-slate-400">{a.use_case}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-4">
        <p className="text-sm font-medium text-slate-200">TSP DP growth (table cells)</p>
        <p className="mt-1 text-xs text-slate-500">
          Values from backend catalog formula n · 2^n (intermediate-stop DP table size).
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          {catalog.dp_growth.map((row) => (
            <button
              key={row.n}
              type="button"
              onClick={() => onSelectN(row.n)}
              className={`rounded-md px-2.5 py-1 text-xs ${
                highlightN === row.n
                  ? "bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/40"
                  : "bg-slate-900 text-slate-400 ring-1 ring-slate-700"
              }`}
            >
              N = {row.n}
            </button>
          ))}
        </div>
        <div className="mt-3 space-y-2">
          {catalog.dp_growth.map((row) => (
            <div key={row.n} className="flex items-center gap-3 text-xs">
              <span className="w-10 text-slate-500">N={row.n}</span>
              <div className="h-2 flex-1 rounded bg-slate-900">
                <div
                  className={`h-2 rounded ${
                    highlightN === row.n ? "bg-sky-400" : "bg-slate-600"
                  }`}
                  style={{ width: `${(row.table_cells / max) * 100}%` }}
                />
              </div>
              <span className="w-20 text-right font-mono text-slate-300">
                {row.table_cells.toLocaleString()}
              </span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
