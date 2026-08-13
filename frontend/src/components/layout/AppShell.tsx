import type { PropsWithChildren } from "react";
import { NavLink } from "react-router-dom";

import { DemoModeBanner } from "@/components/ui/DemoModeBanner";

const linkClass = ({ isActive }: { isActive: boolean }) =>
  `text-sm transition ${
    isActive ? "text-sky-400" : "text-slate-400 hover:text-slate-200"
  }`;

export function AppShell({ children }: PropsWithChildren) {
  return (
    <div className="flex min-h-full flex-col">
      <header className="border-b border-slate-800/80 px-8 py-5">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-6">
          <NavLink
            to="/"
            className="text-sm font-semibold uppercase tracking-[0.18em] text-sky-400"
          >
            Travel Optimization Engine
          </NavLink>
          <nav className="flex items-center gap-6" aria-label="Primary">
            <NavLink to="/" className={linkClass} end>
              Home
            </NavLink>
            <NavLink to="/planner" className={linkClass}>
              Planner
            </NavLink>
            <NavLink to="/algorithms" className={linkClass}>
              Algorithms
            </NavLink>
          </nav>
        </div>
      </header>
      <DemoModeBanner />
      <main className="flex-1">{children}</main>
      <footer className="border-t border-slate-800/80 px-8 py-4 text-center text-xs text-slate-600">
        DSA-first optimization — the LLM explains, it never decides the route.
      </footer>
    </div>
  );
}
