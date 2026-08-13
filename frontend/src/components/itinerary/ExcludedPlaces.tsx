import { useState } from "react";

import { PriorityBadge } from "@/components/planner/PriorityBadge";
import type { TripExplanationResponse } from "@/types/explanation";
import type { TripScheduleResponse } from "@/types/schedule";

export function ExcludedPlaces({
  schedule,
  explanation,
}: {
  schedule: TripScheduleResponse;
  explanation?: TripExplanationResponse | null;
}) {
  const unscheduled = schedule.unscheduled;
  const excluded = schedule.plan.excluded_places;
  const items =
    unscheduled.length > 0
      ? unscheduled.map((u) => ({
          place_id: u.place_id,
          place_name: u.place_name,
          priority: u.priority,
          reason: u.reason,
        }))
      : excluded.map((e) => ({
          place_id: e.place_id,
          place_name: e.place_name,
          priority: e.priority,
          reason: e.reason,
        }));

  const [open, setOpen] = useState(false);
  if (items.length === 0) return null;

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/30">
      <button
        type="button"
        className="flex w-full items-center justify-between px-4 py-3 text-left"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
      >
        <span className="text-sm font-medium text-slate-200">
          Not included
          <span className="ml-2 text-slate-500">{items.length} places</span>
        </span>
        <span className="text-xs text-slate-500">{open ? "Hide" : "Show"}</span>
      </button>
      {open && (
        <ul className="space-y-3 border-t border-slate-800 px-4 py-3">
          {items.map((item) => {
            const why = explanation?.exclusions.find(
              (ex) => ex.place_id === item.place_id,
            );
            return (
              <li key={item.place_id} className="text-sm">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-slate-100">{item.place_name}</span>
                  <PriorityBadge priority={item.priority} />
                </div>
                <p className="mt-1 text-xs text-slate-500">
                  Excluded because: {why?.reason ?? item.reason}
                </p>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
