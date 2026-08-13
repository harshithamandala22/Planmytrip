import { describe, expect, it } from "vitest";

import { filterMapItinerary } from "@/lib/map/filterMap";
import { sampleMap } from "@/test/fixtures";

describe("filterMapItinerary", () => {
  it("returns all markers for all days", () => {
    const { markers } = filterMapItinerary(sampleMap, "all");
    expect(markers).toHaveLength(3);
  });

  it("filters day 2", () => {
    const { markers, segments } = filterMapItinerary(sampleMap, 2);
    expect(markers.map((m) => m.place_id)).toEqual(["p3"]);
    expect(segments).toHaveLength(0);
  });
});
