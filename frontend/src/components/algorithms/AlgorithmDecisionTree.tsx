export function AlgorithmDecisionTree({
  threshold,
  selection,
}: {
  threshold: number;
  selection?: {
    selected_algorithm: string;
    selection_reason: string;
    n: number;
    threshold: number;
  } | null;
}) {
  return (
    <section data-testid="algorithm-decision-tree">
      <h2 className="text-lg font-semibold text-slate-100">
        Why the Planner Chose This Algorithm
      </h2>
      <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/40 p-4 font-mono text-xs text-slate-300">
        <pre className="whitespace-pre leading-relaxed">{`
             Number of stops (N)
                    │
             ┌──────┴──────┐
             │             │
           ≤ ${String(threshold).padEnd(2)}          > ${String(threshold).padEnd(2)}
             │             │
        DP Bitmask     NN + 2-opt
             │             │
         Optimal       Heuristic
`}</pre>
      </div>
      {selection ? (
        <div className="mt-3 rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3 text-sm text-slate-200">
          <p>
            Selected algorithm:{" "}
            <span className="font-semibold text-emerald-200">
              {selection.selected_algorithm}
            </span>
          </p>
          <p className="mt-1 text-xs text-slate-400">{selection.selection_reason}</p>
          <p className="mt-1 text-xs text-slate-500">
            N={selection.n} · threshold={selection.threshold}
          </p>
        </div>
      ) : (
        <p className="mt-3 text-xs text-slate-500">
          Run a multi-stop comparison to see AUTO selection for that N.
        </p>
      )}
    </section>
  );
}
