import { memo, useMemo } from "react";
import { Polyline } from "react-leaflet";

import { dayRouteColor } from "@/lib/map/filterMap";
import { segmentKey } from "@/lib/map/segmentKey";
import type { MapRouteSegment } from "@/types/map";

export const MapRouteLayer = memo(function MapRouteLayer({
  segments,
  selectedSegmentKey,
  emphasisDay,
  onSelect,
}: {
  segments: MapRouteSegment[];
  selectedSegmentKey: string | null;
  emphasisDay: number | "all";
  onSelect?: (key: string) => void;
}) {
  const lines = useMemo(
    () =>
      segments
        .filter((s) => s.geometry.length >= 2)
        .map((segment) => {
          const key = segmentKey(segment);
          const selected = selectedSegmentKey === key;
          const muted =
            emphasisDay !== "all" && segment.day !== emphasisDay && !selected;
          const positions = segment.geometry.map(
            ([lat, lon]) => [lat, lon] as [number, number],
          );
          return (
            <Polyline
              key={key}
              positions={positions}
              pathOptions={{
                color: dayRouteColor(segment.day, selected || !muted),
                weight: selected ? 5 : muted ? 2 : 3.5,
                opacity: muted ? 0.35 : selected ? 0.95 : 0.8,
                dashArray:
                  segment.geometry_source === "DEMO_SYNTHETIC" && !selected
                    ? "6 8"
                    : undefined,
              }}
              eventHandlers={{
                click: () => onSelect?.(key),
              }}
            />
          );
        }),
    [segments, selectedSegmentKey, emphasisDay, onSelect],
  );

  return <>{lines}</>;
});
