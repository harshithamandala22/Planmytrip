import { memo, useEffect, useMemo, useState } from "react";
import {
  MapContainer,
  Marker,
  Popup,
  TileLayer,
  useMap,
} from "react-leaflet";
import L from "leaflet";

import { MapFallback } from "@/components/map/MapFallback";
import { MapPopupContent } from "@/components/map/MapPopup";
import { MapRouteLayer } from "@/components/map/MapRouteLayer";
import { createSequenceIcon } from "@/components/map/sequenceIcon";
import { filterMapItinerary } from "@/lib/map/filterMap";
import { segmentKey } from "@/lib/map/segmentKey";
import type { DayFilter, MapItinerary, MapMarker } from "@/types/map";

import "leaflet/dist/leaflet.css";

function FitBounds({
  markers,
  segments,
}: {
  markers: MapMarker[];
  segments: { geometry: number[][] }[];
}) {
  const map = useMap();
  useEffect(() => {
    const points: L.LatLngExpression[] = [];
    for (const m of markers) {
      points.push([m.latitude, m.longitude]);
    }
    for (const s of segments) {
      for (const [lat, lon] of s.geometry) {
        points.push([lat, lon]);
      }
    }
    if (points.length === 0) return;
    if (points.length === 1) {
      map.setView(points[0] as L.LatLngExpression, 13, { animate: false });
      return;
    }
    const bounds = L.latLngBounds(points as L.LatLngTuple[]);
    map.fitBounds(bounds.pad(0.18), { animate: false });
  }, [map, markers, segments]);
  return null;
}

function PanToSelected({ marker }: { marker: MapMarker | null }) {
  const map = useMap();
  useEffect(() => {
    if (!marker) return;
    map.panTo([marker.latitude, marker.longitude], {
      animate: true,
      duration: 0.35,
    });
  }, [map, marker]);
  return null;
}

export const TravelMap = memo(function TravelMap({
  map,
  selectedDay,
  selectedStopId,
  selectedSegmentKey,
  onSelectStop,
  onSelectSegment,
  stopExtras,
  forceUnavailable = false,
}: {
  map: MapItinerary | null | undefined;
  selectedDay: DayFilter;
  selectedStopId: string | null;
  selectedSegmentKey: string | null;
  onSelectStop: (placeId: string) => void;
  onSelectSegment?: (key: string) => void;
  stopExtras?: Record<
    string,
    {
      travelMinutes?: number | null;
      weatherLine?: string | null;
      reason?: string | null;
      bestTime?: string | null;
    }
  >;
  forceUnavailable?: boolean;
}) {
  const [failed, setFailed] = useState(false);
  const { markers, segments } = useMemo(
    () => filterMapItinerary(map, selectedDay),
    [map, selectedDay],
  );

  const selectedMarker =
    markers.find((m) => m.place_id === selectedStopId) ??
    map?.markers.find((m) => m.place_id === selectedStopId) ??
    null;

  if (forceUnavailable || failed || !map || map.markers.length === 0) {
    return (
      <MapFallback
        reason={
          !map || map.markers.length === 0
            ? "No map coordinates were returned for this itinerary."
            : "The map provider failed to load."
        }
      />
    );
  }

  const center: [number, number] = [
    markers[0]?.latitude ?? map.markers[0].latitude,
    markers[0]?.longitude ?? map.markers[0].longitude,
  ];

  return (
    <div className="relative h-full min-h-[320px] overflow-hidden rounded-xl border border-slate-800">
      {map.is_demo_geometry && (
        <p className="absolute left-3 top-3 z-[500] rounded-md bg-slate-950/80 px-2 py-1 text-[10px] uppercase tracking-wider text-slate-400 ring-1 ring-slate-700">
          Demo route geometry
        </p>
      )}
      {!map.geometry_available && (
        <p className="absolute bottom-3 left-3 z-[500] rounded-md bg-slate-950/80 px-2 py-1 text-[10px] text-amber-200/90 ring-1 ring-amber-500/30">
          Exact map routing unavailable — showing place markers only.
        </p>
      )}
      <MapContainer
        center={center}
        zoom={12}
        className="h-full min-h-[320px] w-full bg-slate-900"
        scrollWheelZoom
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          eventHandlers={{
            tileerror: () => setFailed(true),
          }}
        />
        <FitBounds markers={markers} segments={segments} />
        <PanToSelected marker={selectedMarker} />
        <MapRouteLayer
          segments={segments}
          selectedSegmentKey={selectedSegmentKey}
          emphasisDay={selectedDay}
          onSelect={onSelectSegment}
        />
        {markers.map((marker) => {
          const selected = marker.place_id === selectedStopId;
          const extras = stopExtras?.[marker.place_id];
          return (
            <Marker
              key={`${marker.day}-${marker.place_id}-${marker.sequence}`}
              position={[marker.latitude, marker.longitude]}
              icon={createSequenceIcon(
                marker.sequence,
                marker.priority,
                selected,
              )}
              opacity={
                selectedDay !== "all" && marker.day !== selectedDay ? 0.35 : 1
              }
              eventHandlers={{
                click: () => onSelectStop(marker.place_id),
              }}
            >
              <Popup>
                <MapPopupContent
                  marker={marker}
                  travelMinutes={extras?.travelMinutes}
                  weatherLine={extras?.weatherLine}
                  reason={extras?.reason}
                  bestTime={extras?.bestTime}
                />
              </Popup>
            </Marker>
          );
        })}
      </MapContainer>
      <ul className="sr-only" data-testid="map-marker-list">
        {markers.map((m) => (
          <li key={`${m.day}-${m.place_id}`}>
            <button
              type="button"
              data-testid={`map-marker-${m.place_id}`}
              data-selected={m.place_id === selectedStopId ? "true" : "false"}
              onClick={() => onSelectStop(m.place_id)}
            >
              {m.sequence}. {m.place_name}
            </button>
          </li>
        ))}
      </ul>
      <ul className="sr-only" data-testid="map-segment-list">
        {segments.map((s) => {
          const key = segmentKey(s);
          return (
            <li key={key}>
              <button
                type="button"
                data-testid={`map-segment-${key}`}
                data-selected={selectedSegmentKey === key ? "true" : "false"}
                onClick={() => onSelectSegment?.(key)}
              >
                {s.from_name} → {s.to_name}
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
});
