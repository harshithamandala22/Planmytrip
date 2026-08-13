export type PlacePriority = "MUST_VISIT" | "NICE_TO_HAVE" | "DISCOVERED";

export interface LocationResponse {
  id: string;
  name: string;
  latitude: number;
  longitude: number;
  address: string | null;
  provider: string;
  provider_place_id: string | null;
  source: string;
}

export interface PlaceResponse {
  id: string;
  provider: string;
  provider_place_id: string;
  name: string;
  latitude: number;
  longitude: number;
  address: string | null;
  categories: string[];
  rating: number | null;
  popularity: number | null;
  price_level: number | null;
  estimated_visit_duration_minutes: number | null;
  indoor_outdoor: string;
  accessibility: Record<string, boolean | string>;
  opening_hours: {
    is_24_hours: boolean;
    periods: Array<{ day: string; opens: string; closes: string }>;
  } | null;
  metadata: Record<string, string>;
  default_priority: PlacePriority;
}

export interface PlaceSearchResponse {
  count: number;
  places: PlaceResponse[];
}

export interface PlaceResolveResponse {
  place: PlaceResponse;
  priority: PlacePriority | null;
}

export interface SelectedPlace {
  place: PlaceResponse;
  priority: PlacePriority;
}
