import type { PropsWithChildren, ReactNode } from "react";
import { vi } from "vitest";

vi.mock("leaflet", () => {
  class DivIcon {
    options: unknown;
    constructor(options: unknown) {
      this.options = options;
    }
  }
  class LatLngBounds {
    pad() {
      return this;
    }
  }
  const api = {
    divIcon: (options: unknown) => new DivIcon(options),
    latLngBounds: () => new LatLngBounds(),
    DivIcon,
  };
  return { ...api, default: api };
});

vi.mock("react-leaflet", () => {
  const MapContainer = ({ children }: PropsWithChildren) => (
    <div data-testid="leaflet-map">{children}</div>
  );
  const TileLayer = () => null;
  const Marker = ({
    children,
    eventHandlers,
  }: {
    children?: ReactNode;
    eventHandlers?: { click?: () => void };
  }) => (
    <button
      type="button"
      data-testid="leaflet-marker"
      onClick={() => eventHandlers?.click?.()}
    >
      {children}
    </button>
  );
  const Popup = ({ children }: PropsWithChildren) => <div>{children}</div>;
  const Polyline = ({
    eventHandlers,
  }: {
    eventHandlers?: { click?: () => void };
  }) => (
    <button
      type="button"
      data-testid="leaflet-polyline"
      onClick={() => eventHandlers?.click?.()}
    >
      route
    </button>
  );
  const useMap = () => ({
    fitBounds: vi.fn(),
    setView: vi.fn(),
    panTo: vi.fn(),
  });
  return { MapContainer, TileLayer, Marker, Popup, Polyline, useMap };
});
