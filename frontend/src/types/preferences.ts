import type { TripObjective } from "@/types/trips";

export type WalkingTolerance = "LOW" | "MEDIUM" | "HIGH";
export type TravelPace = "RELAXED" | "MODERATE" | "PACKED";
export type SensitivityLevel = "LOW" | "MEDIUM" | "HIGH";
export type IndoorOutdoorPreference = "INDOOR" | "OUTDOOR" | "BALANCED";
export type BudgetPreference = "BUDGET_FRIENDLY" | "MODERATE" | "PREMIUM";
export type BreakFrequency = "LOW" | "MEDIUM" | "HIGH";

export interface HourWindow {
  start: string;
  end: string;
}

export interface ExtractedPreferences {
  interests: string[];
  walking_tolerance: WalkingTolerance | null;
  travel_pace: TravelPace | null;
  preferred_hours: HourWindow[];
  avoided_hours: HourWindow[];
  avoid_outdoor: HourWindow[];
  indoor_outdoor_preference: IndoorOutdoorPreference | null;
  max_daily_travel_time_minutes: number | null;
  max_daily_distance_km: number | null;
  max_attractions: number | null;
  max_budget: number | null;
  budget_preference: BudgetPreference | null;
  objective: TripObjective | null;
  break_frequency: BreakFrequency | null;
  rain_sensitivity: SensitivityLevel | null;
  heat_sensitivity: SensitivityLevel | null;
}

export interface AppliedPreferences {
  interests: string[];
  objective: TripObjective;
  max_attractions: number | null;
  max_budget: number | null;
  max_daily_travel_time_minutes: number | null;
  preferred_hours: string[];
  avoided_hours: string[];
  walking_tolerance: WalkingTolerance | null;
  travel_pace: TravelPace | null;
  rain_sensitivity: SensitivityLevel | null;
  heat_sensitivity: SensitivityLevel | null;
  indoor_outdoor_preference: IndoorOutdoorPreference | null;
  break_every_minutes: number | null;
}

export interface ConstraintParseResponse {
  preferences: ExtractedPreferences | null;
  constraints: {
    max_budget: number | null;
    max_attractions: number | null;
    max_daily_travel_time_minutes: number | null;
    max_daily_distance_km: number | null;
    preferred_hours: string[];
    avoided_hours: string[];
    indoor_outdoor_preference: string | null;
    objective: TripObjective | null;
    interests: string[];
    break_every_minutes: number | null;
    rain_sensitivity: string | null;
    heat_sensitivity: string | null;
  } | null;
  llm_available: boolean;
  model: string | null;
  provider: string | null;
  prompt_version: string | null;
  confidence: null;
  metadata: Record<string, unknown>;
  message: string | null;
  validation_errors: string[];
}
