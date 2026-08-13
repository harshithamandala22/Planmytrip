import type { DayFilter } from "@/types/map";

export function MapControls({
  days,
  selectedDay,
  onChange,
}: {
  days: number[];
  selectedDay: DayFilter;
  onChange: (day: DayFilter) => void;
}) {
  return (
    <div
      className="flex flex-wrap gap-1.5"
      role="tablist"
      aria-label="Map day filter"
    >
      <button
        type="button"
        role="tab"
        aria-selected={selectedDay === "all"}
        onClick={() => onChange("all")}
        className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
          selectedDay === "all"
            ? "bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/40"
            : "bg-slate-900 text-slate-400 ring-1 ring-slate-700 hover:text-slate-200"
        }`}
      >
        All Days
      </button>
      {days.map((day) => (
        <button
          key={day}
          type="button"
          role="tab"
          aria-selected={selectedDay === day}
          onClick={() => onChange(day)}
          className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
            selectedDay === day
              ? "bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/40"
              : "bg-slate-900 text-slate-400 ring-1 ring-slate-700 hover:text-slate-200"
          }`}
        >
          Day {day}
        </button>
      ))}
    </div>
  );
}
