import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { GraphVisualizer } from "@/components/algorithms/GraphVisualizer";

const places = [
  {
    id: "a",
    name: "A",
    latitude: 13.05,
    longitude: 80.25,
  },
  {
    id: "b",
    name: "B",
    latitude: 13.08,
    longitude: 80.28,
  },
];

describe("GraphVisualizer", () => {
  it("renders nodes and marks exploration state", () => {
    render(
      <GraphVisualizer
        places={places}
        explorationOrder={["a", "b"]}
        pathIds={["a", "b"]}
        stepIndex={0}
      />,
    );
    expect(screen.getByTestId("graph-visualizer")).toBeInTheDocument();
    expect(screen.getByTestId("graph-node-a")).toHaveAttribute(
      "data-state",
      "path",
    );
  });
});
