export interface DayExplanation {
  day: number;
  date: string | null;
  summary: string;
  highlights: string[];
}

export interface PlaceExplanation {
  place_id: string;
  place_name: string;
  reason: string;
  bullets: string[];
}

export interface ExclusionExplanation {
  place_id: string;
  place_name: string;
  reason: string;
  reason_code: string | null;
}

export interface TripExplanationResponse {
  overview: string;
  days: DayExplanation[];
  place_reasons: PlaceExplanation[];
  selection_explanations: PlaceExplanation[];
  exclusions: ExclusionExplanation[];
  tradeoffs: string[];
  weather_notes: string[];
  scheduling_notes: string[];
  algorithm_notes: string[];
  llm_available: boolean;
  used_fallback: boolean;
  model: string | null;
  provider: string | null;
  prompt_version: string | null;
  metadata: Record<string, unknown>;
  message: string | null;
}
