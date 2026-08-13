import type { PlacePriority } from "@/types/places";

const STYLES: Record<PlacePriority, string> = {
  MUST_VISIT: "bg-rose-500/15 text-rose-300 ring-rose-500/30",
  NICE_TO_HAVE: "bg-amber-500/15 text-amber-300 ring-amber-500/30",
  DISCOVERED: "bg-sky-500/15 text-sky-300 ring-sky-500/30",
};

const DOT: Record<PlacePriority, string> = {
  MUST_VISIT: "bg-rose-400",
  NICE_TO_HAVE: "bg-amber-400",
  DISCOVERED: "bg-sky-400",
};

const LABEL: Record<PlacePriority, string> = {
  MUST_VISIT: "MUST VISIT",
  NICE_TO_HAVE: "NICE TO HAVE",
  DISCOVERED: "DISCOVERED",
};

export function PriorityBadge({ priority }: { priority: PlacePriority }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-semibold tracking-wide ring-1 ring-inset ${STYLES[priority]}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${DOT[priority]}`} />
      {LABEL[priority]}
    </span>
  );
}
