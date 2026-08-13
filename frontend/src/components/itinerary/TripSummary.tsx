import { Link } from "react-router-dom";

import { formatCostInr, formatDistanceKm, formatMinutes } from "@/lib/format";
import type { WeatherAwareScheduleResponse } from "@/types/weather";

export function TripSummary({
  result,
  destinationLabel,
}: {
  result: WeatherAwareScheduleResponse;
  destinationLabel?: string | null;
}) {
  const { schedule } = result;
  const selected = schedule.plan.selected_places;
  const must = selected.filter((p) => p.priority === "MUST_VISIT").length;
  const nice = selected.filter((p) => p.priority === "NICE_TO_HAVE").length;
  const discovered = selected.filter((p) => p.priority === "DISCOVERED").length;
  const algorithm =
    typeof schedule.plan.optimization_metadata?.algorithm === "string"
      ? String(schedule.plan.optimization_metadata.algorithm)
      : typeof schedule.scheduling_metadata?.algorithm === "string"
        ? String(schedule.scheduling_metadata.algorithm)
        : null;

  return (
    <section
      className="rounded-xl border border-slate-800 bg-slate-900/50 px-5 py-4"
      data-testid="trip-summary"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-slate-50">
            {destinationLabel ? `${destinationLabel} · ` : ""}
            {schedule.summary.number_of_days}{" "}
            {schedule.summary.number_of_days === 1 ? "Day" : "Days"}
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            {schedule.summary.scheduled_attractions} attractions ·{" "}
            {formatCostInr(schedule.summary.total_cost)} ·{" "}
            {formatMinutes(schedule.summary.total_travel_time_minutes)} travel
          </p>
        </div>
        <div className="flex flex-wrap gap-3 text-xs text-slate-400">
          <span>
            <span className="text-rose-300">{must}</span> MUST VISIT
          </span>
          <span>
            <span className="text-amber-300">{nice}</span> NICE TO HAVE
          </span>
          <span>
            <span className="text-sky-300">{discovered}</span> DISCOVERED
          </span>
        </div>
      </div>
      <dl className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
        <div>
          <dt className="text-slate-500">Total travel</dt>
          <dd className="mt-0.5 text-slate-200">
            {formatMinutes(schedule.summary.total_travel_time_minutes)}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Total distance</dt>
          <dd className="mt-0.5 text-slate-200">
            {formatDistanceKm(schedule.summary.total_distance_km)}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Estimated cost</dt>
          <dd className="mt-0.5 text-slate-200">
            {formatCostInr(schedule.summary.total_cost)}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Objective</dt>
          <dd className="mt-0.5 text-slate-200">
            {schedule.plan.objective.replace(/_/g, " ")}
          </dd>
        </div>
        {algorithm && (
          <div className="col-span-2 sm:col-span-4">
            <dt className="text-slate-500">Algorithm</dt>
            <dd className="mt-0.5 text-slate-200">{algorithm}</dd>
          </div>
        )}
      </dl>
      <div className="mt-4 rounded-lg border border-sky-500/20 bg-sky-500/5 px-3 py-2 text-xs text-slate-300">
        <p className="font-medium text-sky-100">How was this route optimized?</p>
        <Link
          to={`/algorithms?algorithm=${encodeURIComponent(algorithm ?? "AUTO")}`}
          className="mt-1 inline-block text-sky-300 hover:text-sky-200"
        >
          Explore algorithms →
        </Link>
      </div>
    </section>
  );
}
