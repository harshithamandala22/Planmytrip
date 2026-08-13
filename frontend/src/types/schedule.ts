import type { PlacePriority } from "@/types/places";
import type { TripPlanResponse } from "@/types/trips";

export interface TimelineItem {
  kind: string;
  start: string;
  end: string;
  label: string;
  place_id: string | null;
  place_name: string | null;
  priority: PlacePriority | null;
  travel_minutes: number | null;
  distance_km: number | null;
  visit_duration_minutes: number | null;
  meal_type: string | null;
  details: string | null;
}

export interface ItineraryStop {
  place_id: string;
  place_name: string;
  priority: PlacePriority;
  arrival: string;
  departure: string;
  visit_duration_minutes: number;
  travel_from_previous_minutes: number;
  distance_from_previous_km: number;
  estimated_cost: number;
  opening_hours_status: string;
  scheduling_reason: string;
  waited_minutes: number;
}

export interface ItineraryDay {
  day: number;
  date: string;
  start_time: string;
  end_time: string;
  start_location_name: string;
  end_location_name: string | null;
  stops: ItineraryStop[];
  timeline: TimelineItem[];
  travel_time_minutes: number;
  distance_km: number;
  visit_time_minutes: number;
  cost: number;
  utilization: number;
  feasible: boolean;
}

export interface TripScheduleResponse {
  feasible: boolean;
  plan: TripPlanResponse;
  days: ItineraryDay[];
  summary: {
    start_date: string;
    end_date: string;
    number_of_days: number;
    total_travel_time_minutes: number;
    total_distance_km: number;
    total_visit_time_minutes: number;
    total_cost: number;
    scheduled_attractions: number;
    unscheduled_attractions: number;
  };
  unscheduled: {
    place_id: string;
    place_name: string;
    priority: PlacePriority;
    reason_code: string;
    reason: string;
  }[];
  violations: {
    constraint: string;
    severity: string;
    limit: number | string | null;
    actual: number | string | null;
    explanation: string;
  }[];
  relaxations: string[];
  score: {
    opening_hours: number;
    preferred_hours: number;
    avoided_hours: number;
    utilization: number;
    travel_efficiency: number;
    meal_compatibility: number;
    continuity: number;
    total: number;
  } | null;
  scheduling_metadata: Record<string, string | number | boolean>;
  message: string | null;
}
