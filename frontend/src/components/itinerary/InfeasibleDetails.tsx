/** Renders structured 409 infeasibility details from the API. */

type Violation = {
  constraint?: string;
  explanation?: string;
  actual?: string | number;
  limit?: string | number;
};

export function InfeasibleDetails({
  message,
  details,
}: {
  message: string;
  details?: unknown;
}) {
  const payload =
    details && typeof details === "object"
      ? (details as {
          violations?: Violation[];
          relaxation_suggestions?: string[];
        })
      : {};
  const violations = Array.isArray(payload.violations) ? payload.violations : [];
  const suggestions = Array.isArray(payload.relaxation_suggestions)
    ? payload.relaxation_suggestions
    : [];

  return (
    <section
      className="rounded-xl border border-rose-500/30 bg-rose-500/5 px-5 py-5"
      data-testid="infeasible-details"
      role="alert"
    >
      <h2 className="text-base font-semibold text-rose-100">No feasible itinerary</h2>
      <p className="mt-2 max-w-xl text-sm text-slate-300">{message}</p>
      {violations.length > 0 && (
        <div className="mt-4">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Conflicts
          </p>
          <ul className="mt-2 space-y-1 text-xs text-slate-400">
            {violations.slice(0, 6).map((v, i) => (
              <li key={`${v.constraint ?? "v"}-${i}`}>
                {v.explanation ?? String(v.constraint ?? "Constraint conflict")}
              </li>
            ))}
          </ul>
        </div>
      )}
      {suggestions.length > 0 && (
        <div className="mt-4">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Possible changes
          </p>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-300">
            {suggestions.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
