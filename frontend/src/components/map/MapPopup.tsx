import { PriorityBadge } from "@/components/planner/PriorityBadge";
import { clockFromIso, formatMinutes, suitabilityLabel } from "@/lib/format";
import type { PlacePriority } from "@/types/places";
import type { MapMarker } from "@/types/map";

export function MapPopupContent({
  marker,
  travelMinutes,
  weatherLine,
  reason,
  bestTime,
}: {
  marker: MapMarker;
  travelMinutes?: number | null;
  weatherLine?: string | null;
  reason?: string | null;
  bestTime?: string | null;
}) {
  return (
    <div className="min-w-[200px] max-w-[260px] text-slate-800">
      <p className="text-sm font-semibold text-slate-900">{marker.place_name}</p>
      <div className="mt-1">
        <PriorityBadge priority={marker.priority as PlacePriority} />
      </div>
      <p className="mt-2 text-xs text-slate-600">
        {clockFromIso(marker.scheduled_start)} – {clockFromIso(marker.scheduled_end)}
        {marker.visit_duration_minutes != null
          ? ` · ${formatMinutes(marker.visit_duration_minutes)}`
          : ""}
      </p>
      {travelMinutes != null && travelMinutes > 0 && (
        <p className="mt-1 text-xs text-slate-500">
          Travel from previous: {formatMinutes(travelMinutes)}
        </p>
      )}
      {weatherLine && <p className="mt-1 text-xs text-slate-600">{weatherLine}</p>}
      {marker.outdoor_suitability_label && (
        <p className="mt-0.5 text-[11px] uppercase tracking-wide text-slate-500">
          Weather: {suitabilityLabel(marker.outdoor_suitability_label)}
        </p>
      )}
      {bestTime && (
        <p className="mt-1 text-xs text-slate-500">Best time: {bestTime}</p>
      )}
      {reason && <p className="mt-2 text-xs text-slate-600">{reason}</p>}
    </div>
  );
}
