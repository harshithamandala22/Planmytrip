import type { MapRouteSegment } from "@/types/map";

export function segmentKey(segment: MapRouteSegment): string {
  return `${segment.day}-${segment.sequence}-${segment.from_place_id}-${segment.to_place_id}`;
}
