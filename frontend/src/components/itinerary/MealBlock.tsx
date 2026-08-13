import { clockFromIso } from "@/lib/format";
import type { TimelineItem } from "@/types/schedule";

export function MealBlock({ item }: { item: TimelineItem }) {
  return (
    <div
      className="flex gap-3 rounded-lg border border-amber-500/15 bg-amber-500/5 px-3 py-2"
      data-testid="meal-block"
    >
      <span className="w-12 shrink-0 font-mono text-xs text-amber-200/80">
        {clockFromIso(item.start)}
      </span>
      <div>
        <p className="text-sm text-amber-100">{item.label}</p>
        {item.details && (
          <p className="mt-0.5 text-xs text-slate-500">{item.details}</p>
        )}
      </div>
    </div>
  );
}
