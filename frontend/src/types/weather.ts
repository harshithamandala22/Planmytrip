import type { TripExplanationResponse } from "@/types/explanation";
import type { MapItinerary } from "@/types/map";
import type { TripScheduleResponse } from "@/types/schedule";

export interface WeatherSnapshotView {
  timestamp: string;
  temperature_c: number;
  feels_like_c: number;
  precipitation_probability: number;
  precipitation_mm: number;
  wind_speed_kmh: number;
  weather_condition: string;
  humidity: number | null;
}

export interface WeatherAwareScheduleResponse {
  feasible: boolean;
  schedule: TripScheduleResponse;
  weather: {
    available: boolean;
    provider: string | null;
    forecast_range: string | null;
    reason: string | null;
    is_demo: boolean;
    retrieved_at: string | null;
  };
  weather_days: {
    date: string;
    outdoor_suitability: string;
    day_score: number | null;
    min_temperature_c: number | null;
    max_temperature_c: number | null;
    precipitation_probability: number | null;
    dominant_condition: string | null;
    stops: {
      place_id: string;
      place_name: string;
      arrival: string;
      departure: string;
      visit_score: number | null;
      weather_suitability: number | null;
      weather: WeatherSnapshotView | null;
      reasons: string[];
      rescheduled: boolean;
      previous_arrival: string | null;
      previous_departure: string | null;
    }[];
  }[];
  best_times: {
    place_id: string;
    place_name: string;
    recommended_start: string | null;
    recommended_end: string | null;
    score: number | null;
    weather: WeatherSnapshotView | null;
    alternatives: { start: string; end: string; score: number; reasons: string[] }[];
    avoid: { start: string; end: string; score: number; reasons: string[] }[];
    reasons: string[];
    weather_data_available: boolean;
    confidence: string;
  }[];
  reschedule_count: number;
  metadata: Record<string, string | number | boolean>;
  message: string | null;
  explanation?: TripExplanationResponse | Record<string, unknown> | null;
  map?: MapItinerary | null;
}
