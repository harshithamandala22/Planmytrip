import "./../../test/mocks/leaflet";

import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { TravelMap } from "@/components/map/TravelMap";
import { sampleMap } from "@/test/fixtures";

describe("TravelMap", () => {
  it("renders markers for the selected day", () => {
    render(
      <TravelMap
        map={sampleMap}
        selectedDay={1}
        selectedStopId={null}
        selectedSegmentKey={null}
        onSelectStop={vi.fn()}
      />,
    );
    expect(screen.getAllByTestId("map-marker-p1").length).toBeGreaterThan(0);
    expect(screen.getAllByTestId("map-marker-p2").length).toBeGreaterThan(0);
    expect(screen.queryAllByTestId("map-marker-p3")).toHaveLength(0);
  });

  it("marks the selected marker", () => {
    render(
      <TravelMap
        map={sampleMap}
        selectedDay="all"
        selectedStopId="p2"
        selectedSegmentKey={null}
        onSelectStop={vi.fn()}
      />,
    );
    expect(screen.getAllByTestId("map-marker-p2")[0]).toHaveAttribute(
      "data-selected",
      "true",
    );
  });

  it("renders route segments when geometry exists", () => {
    render(
      <TravelMap
        map={sampleMap}
        selectedDay={1}
        selectedStopId={null}
        selectedSegmentKey={null}
        onSelectStop={vi.fn()}
      />,
    );
    expect(screen.getByTestId("map-segment-list").querySelectorAll("button").length).toBe(
      1,
    );
  });

  it("shows fallback when map is forced unavailable", () => {
    render(
      <TravelMap
        map={sampleMap}
        selectedDay="all"
        selectedStopId={null}
        selectedSegmentKey={null}
        onSelectStop={vi.fn()}
        forceUnavailable
      />,
    );
    expect(screen.getByText("Map unavailable")).toBeInTheDocument();
    expect(
      screen.getByText(/itinerary and timeline are still available/i),
    ).toBeInTheDocument();
  });

  it("notifies on marker click", async () => {
    const user = userEvent.setup();
    const onSelectStop = vi.fn();
    render(
      <TravelMap
        map={sampleMap}
        selectedDay="all"
        selectedStopId={null}
        selectedSegmentKey={null}
        onSelectStop={onSelectStop}
      />,
    );
    await user.click(screen.getAllByTestId("map-marker-p1")[0]!);
    expect(onSelectStop).toHaveBeenCalledWith("p1");
  });
});
