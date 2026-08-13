import "@/test/mocks/leaflet";

import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";

import { ItineraryResultView } from "@/components/itinerary/ItineraryResultView";
import { sampleExplanation, sampleResult } from "@/test/fixtures";

function renderView(ui: ReactElement) {
  return render(<MemoryRouter>{ui}</MemoryRouter>);
}

describe("map/timeline synchronization", () => {
  it("timeline click updates map selection state", async () => {
    const user = userEvent.setup();
    renderView(
      <ItineraryResultView
        result={sampleResult()}
        explanation={sampleExplanation}
        destinationLabel="Chennai"
      />,
    );
    await user.click(
      screen.getByTestId("itinerary-stop-p2").querySelector("button")!,
    );
    expect(screen.getAllByTestId("map-marker-p2")[0]).toHaveAttribute(
      "data-selected",
      "true",
    );
    expect(screen.getByTestId("itinerary-stop-p2")).toHaveAttribute(
      "data-selected",
      "true",
    );
  });

  it("map marker click updates timeline selection", async () => {
    const user = userEvent.setup();
    renderView(
      <ItineraryResultView
        result={sampleResult()}
        explanation={sampleExplanation}
      />,
    );
    await user.click(screen.getAllByTestId("map-marker-p1")[0]!);
    expect(screen.getByTestId("itinerary-stop-p1")).toHaveAttribute(
      "data-selected",
      "true",
    );
  });

  it("day change updates map and timeline together", async () => {
    const user = userEvent.setup();
    renderView(
      <ItineraryResultView
        result={sampleResult()}
        explanation={sampleExplanation}
      />,
    );
    await user.click(screen.getByRole("tab", { name: "Day 2" }));
    expect(screen.getByTestId("itinerary-stop-p3")).toBeInTheDocument();
    expect(screen.queryByTestId("itinerary-stop-p1")).not.toBeInTheDocument();
    expect(screen.getAllByTestId("map-marker-p3").length).toBeGreaterThan(0);
    expect(screen.queryAllByTestId("map-marker-p1")).toHaveLength(0);
  });
});
