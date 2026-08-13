import type { DayFilter, MapItinerary, MapMarker, MapRouteSegment } from "@/types/map";

export function filterMarkers(
  markers: MapMarker[],
  day: DayFilter,
): MapMarker[] {
  if (day === "all") return markers;
  return markers.filter((m) => m.day === day);
}

export function filterSegments(
  segments: MapRouteSegment[],
  day: DayFilter,
): MapRouteSegment[] {
  if (day === "all") return segments;
  return segments.filter((s) => s.day === day);
}

export function filterMapItinerary(
  map: MapItinerary | null | undefined,
  day: DayFilter,
): { markers: MapMarker[]; segments: MapRouteSegment[] } {
  if (!map) return { markers: [], segments: [] };
  return {
    markers: filterMarkers(map.markers, day),
    segments: filterSegments(map.segments, day),
  };
}

/** Day-tinted stroke colors (restrained slate/brand palette). */
export function dayRouteColor(day: number, selected: boolean): string {
  const palette = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#fb923c"];
  const base = palette[(Math.max(1, day) - 1) % palette.length] ?? "#38bdf8";
  return selected ? base : `${base}99`;
}
