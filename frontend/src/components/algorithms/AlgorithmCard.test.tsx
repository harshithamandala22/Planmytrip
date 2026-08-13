import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { AlgorithmCard } from "@/components/algorithms/AlgorithmCard";

describe("AlgorithmCard", () => {
  it("renders complexity and optimality", () => {
    render(
      <AlgorithmCard
        card={{
          id: "DIJKSTRA",
          name: "Dijkstra",
          purpose: "Shortest path",
          guarantee: "Optimal",
          complexity: "O((V + E) log V)",
          use_case: "Non-negative weighted graphs",
          problem: "Shortest Path",
          optimal: true,
        }}
      />,
    );
    expect(screen.getByTestId("algorithm-card-DIJKSTRA")).toBeInTheDocument();
    expect(screen.getByTestId("complexity-DIJKSTRA")).toHaveTextContent(
      "O((V + E) log V)",
    );
    expect(screen.getByTestId("optimal-DIJKSTRA")).toHaveTextContent("Optimal");
  });
});
