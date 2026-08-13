import type { WeightType } from "@/types/routes";

export type TourType = "OPEN" | "CLOSED";
export type MultiStopAlgorithm =
  | "AUTO"
  | "DP_BITMASK"
  | "NEAREST_NEIGHBOR"
  | "NEAREST_NEIGHBOR_2OPT";

export interface OptimizationHistoryItem {
  iteration: number;
  cost: number;
}

export interface MultiStopOptimizeResponse {
  feasible: boolean;
  algorithm: string;
  optimal: boolean;
  optimality_verified: boolean;
  tour_type: TourType;
  weight_type: WeightType;
  origin: string;
  origin_name: string;
  destination: string | null;
  destination_name: string | null;
  route: string[];
  route_names: string[];
  ordered_stops: string[];
  total_weight: number;
  total_distance_km: number;
  total_travel_time_minutes: number;
  total_cost: number;
  number_of_stops: number;
  execution_time_ms: number;
  selection_reason: string | null;
  dp_states: number | null;
  iterations: number | null;
  initial_cost: number | null;
  final_cost: number | null;
  improvement_percent: number | null;
  improvement_absolute: number | null;
  optimization_history: OptimizationHistoryItem[];
  reason: string | null;
  message: string | null;
}

export interface MultiStopCompareResultItem {
  algorithm: string;
  feasible: boolean;
  optimal: boolean;
  optimality_verified: boolean;
  total_weight: number;
  total_distance_km: number;
  total_travel_time_minutes: number;
  total_cost: number;
  execution_time_ms: number;
  route: string[];
  route_names: string[];
  dp_states: number | null;
  iterations: number | null;
  initial_cost: number | null;
  final_cost: number | null;
  improvement_percent: number | null;
  optimization_history: OptimizationHistoryItem[];
  construction_steps?: {
    step: number;
    current_place_id: string;
    current_place_name: string;
    chosen_place_id: string | null;
    chosen_place_name: string | null;
    edge_cost: number | null;
    remaining_count: number;
  }[];
  metadata?: Record<string, string | number | boolean>;
  selection_reason?: string | null;
  message: string | null;
}

export interface MultiStopCompareResponse {
  mode: string;
  problem: {
    origin: string;
    destination: string | null;
    weight: WeightType;
    tour_type: TourType;
    n: number;
  };
  results: MultiStopCompareResultItem[];
  skipped: { algorithm: string; reason: string }[];
  best_feasible_algorithm: string | null;
  dp_not_worse_than_heuristics: boolean | null;
  selection?: {
    selected_algorithm: string;
    selection_reason: string;
    n: number;
    threshold: number;
  } | null;
  include_trace?: boolean;
  places?: { id: string; name: string; latitude: number; longitude: number }[];
}
