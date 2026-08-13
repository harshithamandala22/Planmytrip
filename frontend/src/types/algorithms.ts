import type {
  AlgorithmCompareResponse,
  WeightType,
} from "@/types/routes";
import type { MultiStopCompareResponse, TourType } from "@/types/multiStop";

export interface AlgorithmCatalogCard {
  id: string;
  name: string;
  purpose: string;
  guarantee: string;
  complexity: string;
  use_case: string;
  problem: string;
  optimal: boolean | null;
}

export interface DpGrowthRow {
  n: number;
  table_cells: number;
  note: string;
}

export interface AlgorithmCatalogResponse {
  algorithms: AlgorithmCatalogCard[];
  tsp_bitmask_max_n: number;
  two_opt_max_iterations: number;
  dp_growth: DpGrowthRow[];
  why_multiple: string;
}

export interface ConstructionStep {
  step: number;
  current_place_id: string;
  current_place_name: string;
  chosen_place_id: string | null;
  chosen_place_name: string | null;
  edge_cost: number | null;
  remaining_count: number;
}

export interface GraphPlaceNode {
  id: string;
  name: string;
  latitude: number;
  longitude: number;
}

export type { AlgorithmCompareResponse, MultiStopCompareResponse, WeightType, TourType };
