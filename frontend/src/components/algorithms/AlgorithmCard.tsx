import type { AlgorithmCatalogCard } from "@/types/algorithms";

export function AlgorithmCard({ card }: { card: AlgorithmCatalogCard }) {
  const optimalLabel =
    card.optimal === true ? "Optimal" : card.optimal === false ? "Not optimal" : "Conditional";
  return (
    <article
      className="rounded-xl border border-slate-800 bg-slate-900/40 p-4"
      data-testid={`algorithm-card-${card.id}`}
    >
      <h3 className="text-sm font-semibold text-slate-100">{card.name}</h3>
      <dl className="mt-3 space-y-1.5 text-xs text-slate-400">
        <div>
          <dt className="text-slate-500">Purpose</dt>
          <dd className="text-slate-200">{card.purpose}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Guarantee</dt>
          <dd className="text-slate-200">{card.guarantee}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Complexity</dt>
          <dd className="font-mono text-sky-300/90" data-testid={`complexity-${card.id}`}>
            {card.complexity}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Use</dt>
          <dd className="text-slate-200">{card.use_case}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Optimality</dt>
          <dd data-testid={`optimal-${card.id}`}>{optimalLabel}</dd>
        </div>
      </dl>
    </article>
  );
}
