import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { StatusBadge } from "@/components/ui/StatusBadge";
import { api } from "@/lib/api";
import type { HealthResponse } from "@/types/health";

type LoadState = "loading" | "loaded" | "error";

export function LandingPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loadState, setLoadState] = useState<LoadState>("loading");

  useEffect(() => {
    let cancelled = false;
    api
      .getHealth()
      .then((response) => {
        if (!cancelled) {
          setHealth(response);
          setLoadState("loaded");
        }
      })
      .catch(() => {
        if (!cancelled) setLoadState("error");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <section className="relative overflow-hidden">
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top,_rgba(56,189,248,0.12),_transparent_55%),radial-gradient(ellipse_at_bottom_right,_rgba(16,185,129,0.08),_transparent_45%)]"
      />
      <div className="relative mx-auto flex max-w-6xl flex-col gap-16 px-8 py-16 sm:py-20">
        <header className="max-w-3xl">
          <p className="text-xs font-semibold uppercase tracking-[0.25em] text-sky-300/90">
            DSA + Optimization + AI + Real-world APIs
          </p>
          <h1 className="mt-4 text-4xl font-semibold tracking-tight text-white sm:text-5xl">
            Plan smarter.
            <span className="block text-slate-300">Optimize every stop.</span>
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-relaxed text-slate-400">
            An intelligent travel planner that combines real-world travel data with
            graph algorithms, dynamic programming, scheduling, weather, and AI —
            then explains every decision.
          </p>
          <p className="mt-3 max-w-2xl text-sm text-slate-500">
            Intelligent Travel Planning &amp; Route Optimization Engine — a
            constraint-aware system where the LLM interprets preferences and
            narrates results, but never routes or schedules.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link
              to="/planner"
              className="inline-flex rounded-lg bg-sky-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-sky-500"
            >
              Open planner
            </Link>
            <Link
              to="/algorithms"
              className="inline-flex rounded-lg border border-slate-700 bg-slate-900/60 px-5 py-2.5 text-sm font-medium text-slate-200 hover:border-slate-500"
            >
              Algorithm Insights
            </Link>
          </div>
        </header>

        <section>
          <h2 className="text-lg font-semibold text-slate-100">
            Why this isn&apos;t a typical AI travel planner
          </h2>
          <p className="mt-2 max-w-2xl text-sm text-slate-500">
            The LLM understands language. Deterministic engines select, order,
            schedule, and score. The map visualizes. The LLM then explains.
          </p>
          <ol className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {[
              ["LLM", "Understands preferences"],
              ["DSA engine", "Selects and orders places"],
              ["Scheduler", "Fits visits into real time windows"],
              ["Weather engine", "Chooses better visiting times"],
              ["Map + timeline", "Visualizes the result"],
              ["LLM", "Explains the decisions"],
            ].map(([title, body], i) => (
              <li
                key={`${title}-${i}`}
                className="rounded-xl border border-slate-800 bg-slate-900/40 px-4 py-3"
              >
                <p className="text-xs font-semibold uppercase tracking-wider text-sky-300/80">
                  {title}
                </p>
                <p className="mt-1 text-sm text-slate-300">{body}</p>
              </li>
            ))}
          </ol>
        </section>

        <div className="grid gap-4 sm:grid-cols-3">
          <FeatureCard
            title="MUST · NICE · DISCOVERED"
            description="Hybrid planning under one constraint-aware optimizer — MUST VISIT is never silently dropped."
          />
          <FeatureCard
            title="Dijkstra · A* · TSP · 2-opt"
            description="Route optimization is computed by our own algorithms — independently tested and visualized."
          />
          <FeatureCard
            title="Explainable results"
            description="Weather, opening hours, and algorithm choice are grounded in metadata the UI can show."
          />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-sm font-medium text-slate-300">System status</h2>
            {loadState === "loaded" && health && (
              <StatusBadge tone={health.status === "ok" ? "ok" : "warn"}>
                {health.status === "ok" ? "Operational" : "Degraded"}
              </StatusBadge>
            )}
            {loadState === "loading" && (
              <StatusBadge tone="neutral">Checking…</StatusBadge>
            )}
            {loadState === "error" && (
              <StatusBadge tone="error">Backend unreachable</StatusBadge>
            )}
          </div>

          {loadState === "error" && (
            <p className="mt-4 text-sm text-slate-500">
              Could not reach the backend API. Start Docker Compose or the local
              backend (see README).
            </p>
          )}

          {loadState === "loaded" && health && (
            <dl className="mt-5 grid grid-cols-2 gap-4 text-sm sm:grid-cols-4">
              <StatusItem label="Environment" value={health.environment} />
              <StatusItem
                label="Mode"
                value={health.demo_mode ? "Demo" : "Live"}
              />
              <StatusItem
                label="Database"
                value={health.dependencies.database}
                tone={health.dependencies.database === "ok" ? "ok" : "error"}
              />
              <StatusItem
                label="Cache"
                value={health.dependencies.cache}
                tone={health.dependencies.cache === "ok" ? "ok" : "error"}
              />
            </dl>
          )}
        </div>
      </div>
    </section>
  );
}

function FeatureCard({ title, description }: { title: string; description: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-5">
      <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
      <p className="mt-2 text-sm leading-relaxed text-slate-500">{description}</p>
    </div>
  );
}

function StatusItem({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone?: "ok" | "error";
}) {
  return (
    <div>
      <dt className="text-xs uppercase tracking-wide text-slate-500">{label}</dt>
      <dd
        className={`mt-1 font-medium capitalize ${
          tone === "ok"
            ? "text-emerald-400"
            : tone === "error"
              ? "text-rose-400"
              : "text-slate-200"
        }`}
      >
        {value}
      </dd>
    </div>
  );
}
