import { formatMinutes } from "@/lib/format";
import type { WeatherAwareScheduleResponse } from "@/types/weather";

export function InfeasiblePanel({
  result,
}: {
  result: WeatherAwareScheduleResponse;
}) {
  const violations = result.schedule.violations;
  const required = violations.find(
    (v) =>
      String(v.constraint).includes("TRAVEL") ||
      String(v.constraint).includes("MUST") ||
      String(v.constraint).includes("DURATION"),
  );
  const relaxations = result.schedule.relaxations;

  return (
    <section
      className="rounded-xl border border-rose-500/30 bg-rose-500/5 px-5 py-5"
      data-testid="infeasible-panel"
    >
      <h2 className="text-base font-semibold text-rose-100">
        No feasible itinerary
      </h2>
      <p className="mt-2 max-w-xl text-sm text-slate-300">
        The required MUST VISIT locations cannot all fit within your current
        constraints.
      </p>
      {required && (
        <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
          <div>
            <dt className="text-xs text-slate-500">Required</dt>
            <dd className="text-slate-200">
              {typeof required.actual === "number"
                ? formatMinutes(required.actual)
                : String(required.actual ?? "—")}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Available</dt>
            <dd className="text-slate-200">
              {typeof required.limit === "number"
                ? formatMinutes(required.limit)
                : String(required.limit ?? "—")}
            </dd>
          </div>
        </dl>
      )}
      {violations.length > 0 && (
        <ul className="mt-4 space-y-1 text-xs text-slate-400">
          {violations.slice(0, 4).map((v) => (
            <li key={`${v.constraint}-${v.explanation}`}>
              {v.explanation}
            </li>
          ))}
        </ul>
      )}
      {relaxations.length > 0 && (
        <div className="mt-4">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Suggestions
          </p>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-300">
            {relaxations.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
