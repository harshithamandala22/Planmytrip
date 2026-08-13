import { AlgorithmCard } from "@/components/algorithms/AlgorithmCard";
import type { AlgorithmCatalogResponse } from "@/types/algorithms";

export function AlgorithmOverview({
  catalog,
}: {
  catalog: AlgorithmCatalogResponse | null;
}) {
  if (!catalog) {
    return (
      <p className="text-sm text-slate-500">Loading algorithm catalog…</p>
    );
  }
  return (
    <section data-testid="algorithm-overview">
      <h2 className="text-lg font-semibold text-slate-100">Algorithm Overview</h2>
      <p className="mt-1 text-sm text-slate-500">
        Complexity and guarantees from the project&apos;s algorithm documentation —
        not invented in the UI.
      </p>
      <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
        {catalog.algorithms.map((card) => (
          <AlgorithmCard key={card.id} card={card} />
        ))}
      </div>
      <p className="mt-4 rounded-lg border border-slate-800 bg-slate-950/50 p-3 text-sm text-slate-300">
        {catalog.why_multiple}
      </p>
    </section>
  );
}
