import { describe, expect, it } from "vitest";

import { ApiError, formatApiError } from "@/lib/api";

describe("formatApiError", () => {
  it("maps 409 infeasible plans", () => {
    const err = new ApiError("too many must visits", 409, {}, "infeasible_plan");
    expect(formatApiError(err, "fallback")).toContain("must");
  });

  it("maps 429 rate limits", () => {
    const err = new ApiError("rate limited", 429, {}, "rate_limited");
    expect(formatApiError(err, "fallback").toLowerCase()).toContain("rate");
  });

  it("maps network failures", () => {
    expect(formatApiError(new TypeError("Failed to fetch"), "x")).toMatch(/Network/i);
    expect(formatApiError(new ApiError("n", 0), "x")).toMatch(/Network/i);
  });

  it("uses fallback for unknown errors", () => {
    expect(formatApiError("boom", "Something failed")).toBe("Something failed");
  });
});
