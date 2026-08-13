import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ItineraryTimeline } from "@/components/itinerary/ItineraryTimeline";
import { sampleExplanation, sampleResult } from "@/test/fixtures";

describe("ItineraryTimeline", () => {
  const result = sampleResult();

  it("renders stops in backend order with travel and meal blocks", () => {
    render(
      <ItineraryTimeline
        days={result.schedule.days}
        weatherDays={result.weather_days}
        weatherAvailable
        bestTimes={result.best_times}
        map={result.map}
        explanation={sampleExplanation}
        selectedDay={1}
        selectedStopId={null}
        expandedStopId={null}
        selectedSegmentKey={null}
        onSelectStop={vi.fn()}
        onToggleExpand={vi.fn()}
        onSelectSegment={vi.fn()}
      />,
    );
    const stops = screen.getAllByTestId(/itinerary-stop-/);
    expect(stops[0]).toHaveTextContent("Kapaleeshwarar Temple");
    expect(stops[1]).toHaveTextContent("San Thome Basilica");
    expect(screen.getByTestId(/travel-segment-/)).toBeInTheDocument();
    expect(screen.getByTestId("meal-block")).toHaveTextContent("Lunch");
  });

  it("filters by day", () => {
    render(
      <ItineraryTimeline
        days={result.schedule.days}
        weatherDays={result.weather_days}
        weatherAvailable
        bestTimes={[]}
        map={result.map}
        selectedDay={2}
        selectedStopId={null}
        expandedStopId={null}
        selectedSegmentKey={null}
        onSelectStop={vi.fn()}
        onToggleExpand={vi.fn()}
        onSelectSegment={vi.fn()}
      />,
    );
    expect(screen.getByTestId("itinerary-stop-p3")).toBeInTheDocument();
    expect(screen.queryByTestId("itinerary-stop-p1")).not.toBeInTheDocument();
  });

  it("selects and expands a stop", async () => {
    const user = userEvent.setup();
    const onSelectStop = vi.fn();
    const onToggleExpand = vi.fn();
    render(
      <ItineraryTimeline
        days={result.schedule.days}
        weatherDays={result.weather_days}
        weatherAvailable
        bestTimes={[]}
        map={result.map}
        selectedDay={1}
        selectedStopId="p1"
        expandedStopId={null}
        selectedSegmentKey={null}
        onSelectStop={onSelectStop}
        onToggleExpand={onToggleExpand}
        onSelectSegment={vi.fn()}
      />,
    );
    expect(screen.getByTestId("itinerary-stop-p1")).toHaveAttribute(
      "data-selected",
      "true",
    );
    const stop = screen.getByTestId("itinerary-stop-p1");
    await user.click(stop.querySelector("button[aria-expanded]")!);
    expect(onToggleExpand).toHaveBeenCalledWith("p1");
  });
});
