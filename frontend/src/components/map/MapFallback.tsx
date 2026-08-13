export function MapFallback({
  reason,
}: {
  reason?: string | null;
}) {
  return (
    <div
      className="flex h-full min-h-[280px] flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-950/60 px-6 text-center"
      role="status"
    >
      <p className="text-sm font-medium text-slate-200">Map unavailable</p>
      <p className="mt-2 max-w-sm text-xs text-slate-500">
        Your itinerary and timeline are still available.
      </p>
      {reason && <p className="mt-2 text-[11px] text-slate-600">{reason}</p>}
    </div>
  );
}
