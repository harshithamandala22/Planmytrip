import { API_BASE_URL } from "@/lib/config";
import type { HealthResponse } from "@/types/health";
import type {
  LocationResponse,
  PlacePriority,
  PlaceResolveResponse,
  PlaceSearchResponse,
} from "@/types/places";
import type {
  MultiStopAlgorithm,
  MultiStopCompareResponse,
  MultiStopOptimizeResponse,
  TourType,
} from "@/types/multiStop";
import type { TripScheduleResponse } from "@/types/schedule";
import type { TripExplanationResponse } from "@/types/explanation";
import type { ConstraintParseResponse } from "@/types/preferences";
import type { TripConstraintsInput, TripObjective, TripPlanResponse } from "@/types/trips";
import type { WeatherAwareScheduleResponse } from "@/types/weather";
import type { AlgorithmCatalogResponse } from "@/types/algorithms";
import type {
  AlgorithmCompareResponse,
  ShortestPathAlgorithm,
  ShortestPathResponse,
  WeightType,
} from "@/types/routes";

class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public details?: unknown,
    public code?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

type ErrorBody = {
  error?: string;
  message?: string;
  details?: unknown;
};

function messageForStatus(status: number, fallback: string, code?: string): string {
  if (status === 409 || code === "infeasible_plan") {
    return fallback || "This trip cannot satisfy the required constraints.";
  }
  if (status === 429 || code === "rate_limited") {
    return fallback || "The service is rate-limited. Please retry shortly.";
  }
  if (status === 503 || code === "provider_unavailable") {
    return fallback || "An external provider is temporarily unavailable.";
  }
  if (status === 422 || code === "validation_error") {
    return fallback || "The request failed validation.";
  }
  if (status === 404) {
    return fallback || "The requested resource was not found.";
  }
  if (status === 0) {
    return "Network error — could not reach the API. Check that the backend is running.";
  }
  return fallback;
}

/** Human-readable error for UI panels (status-aware). */
export function formatApiError(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    return messageForStatus(err.status, err.message || fallback, err.code);
  }
  if (err instanceof TypeError) {
    return "Network error — could not reach the API. Check that the backend is running.";
  }
  return fallback;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
      ...init,
    });
  } catch {
    throw new ApiError(
      "Network error — could not reach the API. Check that the backend is running.",
      0,
    );
  }

  if (!response.ok) {
    let details: unknown;
    let code: string | undefined;
    let message = `Request to ${path} failed with status ${response.status}`;
    try {
      const body = (await response.json()) as ErrorBody;
      if (body.message) message = body.message;
      if (body.error) code = body.error;
      details = body.details ?? body;
      message = messageForStatus(response.status, message, code);
    } catch {
      message = messageForStatus(response.status, message);
    }
    throw new ApiError(message, response.status, details, code);
  }

  return (await response.json()) as T;
}

export const api = {
  getHealth: () => request<HealthResponse>("/health"),

  resolveLocation: (query: string) =>
    request<LocationResponse>("/locations/resolve", {
      method: "POST",
      body: JSON.stringify({ query }),
    }),

  searchPlaces: (payload: {
    latitude: number;
    longitude: number;
    query?: string;
    category?: string;
    radius?: number;
    limit?: number;
  }) =>
    request<PlaceSearchResponse>("/places/search", {
      method: "POST",
      body: JSON.stringify({
        location: { latitude: payload.latitude, longitude: payload.longitude },
        query: payload.query,
        category: payload.category,
        radius: payload.radius,
        limit: payload.limit,
      }),
    }),

  resolvePlace: (payload: {
    query?: string;
    provider_place_id?: string;
    priority?: PlacePriority;
  }) =>
    request<PlaceResolveResponse>("/places/resolve", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  shortestPath: (payload: {
    origin: string;
    destination: string;
    weight: WeightType;
    algorithm?: ShortestPathAlgorithm;
    place_ids?: string[];
  }) =>
    request<ShortestPathResponse>("/route/shortest-path", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  algorithmCatalog: () => request<AlgorithmCatalogResponse>("/algorithms/catalog"),

  compareAlgorithms: (payload: {
    origin: string;
    destination: string;
    weight: WeightType;
    place_ids?: string[];
    include_trace?: boolean;
  }) =>
    request<AlgorithmCompareResponse>("/algorithms/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  optimizeMultiStop: (payload: {
    origin: string;
    stops: string[];
    destination?: string | null;
    weight: WeightType;
    algorithm: MultiStopAlgorithm;
    tour_type: TourType;
  }) =>
    request<MultiStopOptimizeResponse>("/route/optimize", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  compareMultiStop: (payload: {
    origin: string;
    stops: string[];
    destination?: string | null;
    weight: WeightType;
    tour_type: TourType;
    include_trace?: boolean;
  }) =>
    request<MultiStopCompareResponse>("/algorithms/compare-multi-stop", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  planTrip: (payload: {
    origin: string;
    must_visit: string[];
    nice_to_have: string[];
    discovered: string[];
    destination?: string | null;
    constraints: TripConstraintsInput;
    objective: TripObjective;
    interests: string[];
    tour_type?: TourType;
    discover_additional?: boolean;
  }) =>
    request<TripPlanResponse>("/trips/plan", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  scheduleTrip: (payload: ScheduleTripPayload) =>
    request<TripScheduleResponse>("/trips/schedule", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  weatherAwareSchedule: (payload: ScheduleTripPayload) =>
    request<WeatherAwareScheduleResponse>("/trips/weather-aware-schedule", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  parseConstraints: (text: string) =>
    request<ConstraintParseResponse>("/constraints/parse", {
      method: "POST",
      body: JSON.stringify({ text }),
    }),

  explainTrip: (payload: {
    weather_aware?: WeatherAwareScheduleResponse;
    schedule?: TripScheduleResponse;
    plan?: TripPlanResponse;
    preferences?: Record<string, unknown>;
  }) =>
    request<TripExplanationResponse>("/trips/explanation", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

type ScheduleTripPayload = {
  origin: string;
  must_visit: string[];
  nice_to_have: string[];
  discovered: string[];
  destination?: string | null;
  accommodation?: string | null;
  constraints: TripConstraintsInput;
  objective: TripObjective;
  interests: string[];
  tour_type?: TourType;
  discover_additional?: boolean;
  start_date: string;
  end_date: string;
  day_start?: string;
  day_end?: string;
  return_to_accommodation?: boolean;
  meal_duration_minutes?: {
    breakfast?: number;
    lunch?: number;
    dinner?: number;
  };
  break_duration_minutes?: number;
  break_every_minutes?: number;
  preferred_hours?: string[];
  avoided_hours?: string[];
  avoided_hours_hard?: boolean;
  allow_wait_for_opening?: boolean;
  max_daily_travel_time_minutes?: number | null;
  max_daily_distance_km?: number | null;
  max_attractions_per_day?: number | null;
  min_attractions_per_day?: number | null;
  rain_sensitivity?: string | null;
  heat_sensitivity?: string | null;
  include_explanation?: boolean;
};

export { ApiError };
