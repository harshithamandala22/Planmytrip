import type { ConstructionStep } from "@/types/algorithms";

export function NearestNeighborVisualizer({
  steps,
  routeNames,
}: {
  steps: ConstructionStep[];
  routeNames: string[];
}) {
  if (steps.length === 0) {
    return (
      <div data-testid="nn-visualizer">
        <p className="text-xs text-amber-200/80">
          Construction steps unavailable (enable include_trace).
        </p>
        {routeNames.length > 0 && (
          <p className="mt-2 text-sm text-slate-300">{routeNames.join(" → ")}</p>
        )}
      </div>
    );
  }

  return (
    <ol className="space-y-2" data-testid="nn-visualizer">
      {steps.map((step) => (
        <li
          key={step.step}
          className="rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-2 text-sm text-slate-300"
        >
          <p>
            <span className="text-slate-500">Current:</span> {step.current_place_name}
          </p>
          <p>
            <span className="text-slate-500">Nearest unvisited:</span>{" "}
            {step.chosen_place_name ?? "—"}
          </p>
          <p>
            <span className="text-slate-500">Choose:</span> {step.current_place_name} →{" "}
            {step.chosen_place_name}
            {step.edge_cost != null ? ` (${step.edge_cost.toFixed(2)})` : ""}
          </p>
        </li>
      ))}
    </ol>
  );
}
