import { clockFromIso } from "@/lib/format";
import type { TimelineItem } from "@/types/schedule";

export function BreakBlock({ item }: { item: TimelineItem }) {
  const isWait = item.kind === "WAIT";
  return (
    <div
      className={`flex gap-3 rounded-lg px-3 py-2 ${
        isWait
          ? "border border-slate-700/60 bg-slate-900/40"
          : "border border-slate-700/40 bg-slate-900/30"
      }`}
      data-testid={isWait ? "wait-block" : "break-block"}
    >
      <span className="w-12 shrink-0 font-mono text-xs text-slate-500">
        {clockFromIso(item.start)}
      </span>
      <div>
        <p className="text-sm text-slate-300">{item.label}</p>
        {item.details && (
          <p className="mt-0.5 text-xs text-slate-500">{item.details}</p>
        )}
      </div>
    </div>
  );
}
