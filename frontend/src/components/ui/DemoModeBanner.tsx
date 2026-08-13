import { useEffect, useState } from "react";

import { api } from "@/lib/api";

export function DemoModeBanner() {
  const [demo, setDemo] = useState<boolean | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .getHealth()
      .then((h) => {
        if (!cancelled) setDemo(h.demo_mode);
      })
      .catch(() => {
        if (!cancelled) setDemo(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (demo !== true) return null;

  return (
    <div
      className="border-b border-amber-500/20 bg-amber-500/10 px-8 py-2 text-center text-xs text-amber-100/90"
      data-testid="demo-mode-banner"
      role="status"
    >
      <span className="font-semibold text-amber-200">Demo Mode</span>
      <span className="mx-2 text-amber-200/50">·</span>
      Using deterministic sample data — works without external API credentials.
      Production providers can be enabled via environment configuration.
    </div>
  );
}
