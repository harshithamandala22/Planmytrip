import type { ReactNode } from "react";

type Tone = "ok" | "warn" | "error" | "neutral";

const TONE_STYLES: Record<Tone, string> = {
  ok: "bg-emerald-500/10 text-emerald-400 ring-emerald-500/30",
  warn: "bg-amber-500/10 text-amber-400 ring-amber-500/30",
  error: "bg-rose-500/10 text-rose-400 ring-rose-500/30",
  neutral: "bg-slate-500/10 text-slate-400 ring-slate-500/30",
};

export function StatusBadge({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset ${TONE_STYLES[tone]}`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {children}
    </span>
  );
}
