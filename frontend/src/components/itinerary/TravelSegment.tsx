import {
  formatDistanceKm,
  formatMinutes,
  travelModeLabel,
} from "@/lib/format";

export function TravelSegmentBlock({
  minutes,
  distanceKm,
  travelMode,
  selected,
  onSelect,
  segmentKey,
}: {
  minutes: number | null | undefined;
  distanceKm?: number | null;
  travelMode?: string | null;
  selected?: boolean;
  onSelect?: () => void;
  segmentKey?: string;
}) {
  return (
    <div
      className={`my-1 flex items-stretch gap-3 pl-2 ${
        selected ? "text-sky-300" : "text-slate-500"
      }`}
      data-testid={segmentKey ? `travel-segment-${segmentKey}` : "travel-segment"}
    >
      <div className="flex w-6 flex-col items-center">
        <div className="h-full w-px grow bg-slate-700" />
        <span aria-hidden className="text-sm leading-none">
          ↓
        </span>
      </div>
      <button
        type="button"
        onClick={onSelect}
        className={`rounded-md px-2 py-1 text-left text-xs transition ${
          selected
            ? "bg-sky-500/10 ring-1 ring-sky-400/40"
            : onSelect
              ? "hover:bg-slate-900 hover:text-slate-300"
              : ""
        }`}
      >
        <span className="font-medium">{formatMinutes(minutes)}</span>
        {distanceKm != null && distanceKm > 0 && (
          <span> · {formatDistanceKm(distanceKm)}</span>
        )}
        {travelMode && <span> · {travelModeLabel(travelMode)}</span>}
      </button>
    </div>
  );
}
