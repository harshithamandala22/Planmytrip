import { useMemo } from "react";

import type { GraphPlaceNode } from "@/types/algorithms";

type NodeState = "unvisited" | "explored" | "current" | "path" | "frontier";

const FILL: Record<NodeState, string> = {
  unvisited: "#334155",
  explored: "#0ea5e9",
  current: "#fbbf24",
  path: "#34d399",
  frontier: "#a78bfa",
};

export function GraphVisualizer({
  places,
  explorationOrder = [],
  pathIds = [],
  stepIndex = null,
  width = 520,
  height = 320,
}: {
  places: GraphPlaceNode[];
  explorationOrder?: string[];
  pathIds?: string[];
  stepIndex?: number | null;
  width?: number;
  height?: number;
}) {
  const layout = useMemo(() => {
    if (places.length === 0) return [];
    const lats = places.map((p) => p.latitude);
    const lons = places.map((p) => p.longitude);
    const minLat = Math.min(...lats);
    const maxLat = Math.max(...lats);
    const minLon = Math.min(...lons);
    const maxLon = Math.max(...lons);
    const pad = 28;
    return places.map((p) => {
      const x =
        maxLon === minLon
          ? width / 2
          : pad + ((p.longitude - minLon) / (maxLon - minLon)) * (width - pad * 2);
      const y =
        maxLat === minLat
          ? height / 2
          : pad + ((maxLat - p.latitude) / (maxLat - minLat)) * (height - pad * 2);
      return { ...p, x, y };
    });
  }, [places, width, height]);

  const exploredSet = new Set(
    stepIndex == null
      ? explorationOrder
      : explorationOrder.slice(0, Math.max(0, stepIndex + 1)),
  );
  const currentId =
    stepIndex != null && stepIndex >= 0 ? explorationOrder[stepIndex] : null;
  const pathSet = new Set(pathIds);

  const pathLines = useMemo(() => {
    const byId = new Map(layout.map((n) => [n.id, n]));
    const lines: { x1: number; y1: number; x2: number; y2: number }[] = [];
    for (let i = 0; i < pathIds.length - 1; i++) {
      const a = byId.get(pathIds[i]!);
      const b = byId.get(pathIds[i + 1]!);
      if (a && b) lines.push({ x1: a.x, y1: a.y, x2: b.x, y2: b.y });
    }
    return lines;
  }, [layout, pathIds]);

  if (layout.length === 0) {
    return (
      <p className="text-xs text-slate-500">No graph coordinates available.</p>
    );
  }

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="h-auto w-full rounded-lg border border-slate-800 bg-slate-950"
      data-testid="graph-visualizer"
      role="img"
      aria-label="Travel graph visualization"
    >
      {pathLines.map((line, i) => (
        <line
          key={`path-${i}`}
          x1={line.x1}
          y1={line.y1}
          x2={line.x2}
          y2={line.y2}
          stroke="#34d399"
          strokeWidth={2.5}
          strokeOpacity={0.85}
        />
      ))}
      {layout.map((node) => {
        let state: NodeState = "unvisited";
        if (pathSet.has(node.id)) state = "path";
        else if (node.id === currentId) state = "current";
        else if (exploredSet.has(node.id)) state = "explored";
        return (
          <g key={node.id} data-testid={`graph-node-${node.id}`} data-state={state}>
            <circle cx={node.x} cy={node.y} r={9} fill={FILL[state]} />
            <text
              x={node.x}
              y={node.y - 14}
              textAnchor="middle"
              className="fill-slate-300 text-[10px]"
            >
              {node.name.length > 18 ? `${node.name.slice(0, 16)}…` : node.name}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
