/** Frontend map models — mirror backend MapItineraryResponse (Phase 11). */

export type GeometrySource = "NONE" | "DEMO_SYNTHETIC" | "PROVIDER" | string;

export interface MapMarker {
  place_id: string;
  place_name: string;
  latitude: number;
  longitude: number;
  day: number;
  sequence: number;
  priority: string;
  scheduled_start: string | null;
  scheduled_end: string | null;
  visit_duration_minutes: number | null;
  weather_suitability: number | null;
  outdoor_suitability_label: string | null;
}

export interface MapRouteSegment {
  day: number;
  sequence: number;
  from_place_id: string;
  to_place_id: string;
  from_name: string;
  to_name: string;
  distance_km: number;
  duration_minutes: number;
  travel_mode: string;
  geometry: number[][];
  geometry_source: GeometrySource;
}

export interface MapItinerary {
  markers: MapMarker[];
  segments: MapRouteSegment[];
  days: number[];
  bounds: number[] | null;
  geometry_available: boolean;
  is_demo_geometry: boolean;
}

export type DayFilter = "all" | number;
