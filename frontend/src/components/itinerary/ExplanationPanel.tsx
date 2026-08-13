import type { TripExplanationResponse } from "@/types/explanation";

export function ExplanationPanel({
  explanation,
  onRefresh,
  busy,
}: {
  explanation: TripExplanationResponse | null;
  onRefresh?: () => void;
  busy?: boolean;
}) {
  return (
    <section className="rounded-xl border border-teal-500/20 bg-teal-500/5 px-4 py-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-teal-100">
          Why this itinerary?
        </h3>
        {onRefresh && (
          <button
            type="button"
            disabled={busy}
            onClick={onRefresh}
            className="rounded-md border border-teal-500/40 px-2.5 py-1 text-xs text-teal-200 hover:bg-teal-500/10 disabled:opacity-50"
          >
            {busy ? "Explaining…" : explanation ? "Refresh" : "Explain"}
          </button>
        )}
      </div>
      {explanation ? (
        <div className="mt-3 space-y-3 text-sm text-slate-200">
          <p>{explanation.overview}</p>
          {explanation.algorithm_notes[0] && (
            <p className="text-xs text-slate-400">
              <span className="font-medium text-slate-300">Optimization: </span>
              {explanation.algorithm_notes[0]}
            </p>
          )}
          {explanation.weather_notes[0] && (
            <p className="text-xs text-slate-400">
              {explanation.weather_notes[0]}
            </p>
          )}
          {explanation.used_fallback && explanation.message && (
            <p className="text-xs text-amber-200/80">{explanation.message}</p>
          )}
          {explanation.days.map((d) => (
            <div key={d.day} className="border-t border-teal-500/10 pt-2">
              <p className="text-xs font-semibold uppercase tracking-wider text-teal-300/80">
                Why this day? · Day {d.day}
                {d.date ? ` — ${d.date}` : ""}
              </p>
              <p className="mt-1 text-xs text-slate-300">{d.summary}</p>
            </div>
          ))}
        </div>
      ) : (
        <p className="mt-2 text-xs text-slate-500">
          Explanations come from the backend narration layer — never recalculated
          in the UI.
        </p>
      )}
    </section>
  );
}
