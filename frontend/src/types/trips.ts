import type { MultiStopOptimizeResponse } from "@/types/multiStop";
import type { PlacePriority } from "@/types/places";

export type TripObjective =
  | "BALANCED"
  | "MINIMUM_TRAVEL"
  | "MAXIMUM_EXPERIENCES"
  | "BUDGET_FRIENDLY"
  | "RELAXED";

export interface TripConstraintsInput {
  max_budget?: number | null;
  max_attractions?: number | null;
  min_attractions?: number | null;
  max_visit_duration_minutes?: number | null;
  max_total_travel_time_minutes?: number | null;
  max_total_distance_km?: number | null;
}

export interface SelectedPlacePlan {
  place_id: string;
  place_name: string;
  priority: PlacePriority;
  score: number;
  estimated_cost: number;
  visit_duration_minutes: number;
}

export interface ExcludedPlacePlan {
  place_id: string;
  place_name: string;
  priority: PlacePriority;
  reason_code: string;
  reason: string;
  score: number | null;
}

export interface TripPlanResponse {
  feasible: boolean;
  objective: TripObjective;
  selected_places: SelectedPlacePlan[];
  excluded_places: ExcludedPlacePlan[];
  route: MultiStopOptimizeResponse | null;
  constraints: Record<string, { limit: number | null; used: number | null }>;
  violations: {
    constraint: string;
    severity: string;
    limit: number | string | null;
    actual: number | string | null;
    explanation: string;
  }[];
  selection_metadata: Record<string, string | number | boolean>;
  optimization_metadata: Record<string, string | number | boolean>;
  relaxation_suggestions: string[];
  message: string | null;
}
