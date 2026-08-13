export type WeightType = "DISTANCE" | "TRAVEL_TIME" | "COST";
export type ShortestPathAlgorithm = "DIJKSTRA" | "ASTAR";
export type AlgorithmMode = ShortestPathAlgorithm | "COMPARE";

export interface ShortestPathResponse {
  algorithm: string;
  found: boolean;
  path: string[];
  path_names: string[];
  weight_type: WeightType;
  total_weight: number;
  total_distance_km: number;
  total_travel_time_minutes: number;
  total_cost: number;
  nodes_explored: number;
  execution_time_ms: number;
  message: string | null;
  exploration_order?: string[];
}

export interface AlgorithmCompareResultItem {
  algorithm: string;
  found: boolean;
  total_weight: number;
  total_distance_km: number;
  total_travel_time_minutes: number;
  total_cost: number;
  nodes_explored: number;
  execution_time_ms: number;
  path: string[];
  path_names: string[];
  exploration_order?: string[];
  message: string | null;
}

export interface AlgorithmCompareResponse {
  problem: {
    origin: string;
    destination: string;
    weight: WeightType;
  };
  results: AlgorithmCompareResultItem[];
  comparison: {
    same_optimal_cost: boolean;
    nodes_explored_difference: number;
    nodes_explored_reduction_percent?: number | null;
  };
  graph?: {
    nodes: number;
    edges: number;
    directed: boolean;
    weight: string;
    travel_mode: string;
  } | null;
  places?: { id: string; name: string; latitude: number; longitude: number }[];
  include_trace?: boolean;
}
