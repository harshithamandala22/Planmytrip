import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { MultiStopComparison } from "@/components/algorithms/MultiStopComparison";
import type { MultiStopCompareResponse } from "@/types/multiStop";

const sample: MultiStopCompareResponse = {
  mode: "multi_stop",
  problem: {
    origin: "A",
    destination: "C",
    weight: "DISTANCE",
    tour_type: "OPEN",
    n: 2,
  },
  results: [
    {
      algorithm: "DP_BITMASK",
      feasible: true,
      optimal: true,
      optimality_verified: true,
      total_weight: 82.4,
      total_distance_km: 82.4,
      total_travel_time_minutes: 120,
      total_cost: 100,
      execution_time_ms: 12,
      route: ["a", "b", "c"],
      route_names: ["A", "B", "C"],
      dp_states: 12,
      iterations: null,
      initial_cost: null,
      final_cost: 82.4,
      improvement_percent: null,
      optimization_history: [],
      message: null,
    },
    {
      algorithm: "NEAREST_NEIGHBOR",
      feasible: true,
      optimal: false,
      optimality_verified: false,
      total_weight: 97.2,
      total_distance_km: 97.2,
      total_travel_time_minutes: 140,
      total_cost: 120,
      execution_time_ms: 1,
      route: ["a", "c", "b"],
      route_names: ["A", "C", "B"],
      dp_states: null,
      iterations: null,
      initial_cost: null,
      final_cost: 97.2,
      improvement_percent: null,
      optimization_history: [],
      message: null,
    },
  ],
  skipped: [],
  best_feasible_algorithm: "DP_BITMASK",
  dp_not_worse_than_heuristics: true,
};

describe("MultiStopComparison", () => {
  it("renders algorithm metrics from backend payload", () => {
    render(<MultiStopComparison result={sample} />);
    expect(screen.getByTestId("multi-row-DP_BITMASK")).toHaveTextContent("82.40");
    expect(screen.getByTestId("multi-row-NEAREST_NEIGHBOR")).toHaveTextContent(
      "97.20",
    );
  });
});
