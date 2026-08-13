import { useEffect, useMemo, useRef } from "react";

import { ExcludedPlaces } from "@/components/itinerary/ExcludedPlaces";
import { ExplanationPanel } from "@/components/itinerary/ExplanationPanel";
import { InfeasiblePanel } from "@/components/itinerary/InfeasiblePanel";
import { ItineraryTimeline } from "@/components/itinerary/ItineraryTimeline";
import { TripSummary } from "@/components/itinerary/TripSummary";
import { MapControls } from "@/components/map/MapControls";
import { TravelMap } from "@/components/map/TravelMap";
import { useItinerarySelection } from "@/hooks/useItinerarySelection";
import { clockFromIso } from "@/lib/format";
import type { TripExplanationResponse } from "@/types/explanation";
import type { WeatherAwareScheduleResponse } from "@/types/weather";

export function ItineraryResultView({
  result,
  explanation,
  destinationLabel,
  onRefreshExplanation,
  explainBusy,
}: {
  result: WeatherAwareScheduleResponse;
  explanation: TripExplanationResponse | null;
  destinationLabel?: string | null;
  onRefreshExplanation?: () => void;
  explainBusy?: boolean;
}) {
  const selection = useItinerarySelection("all");
  const timelineRef = useRef<HTMLDivElement>(null);

  const dayNumbers = useMemo(() => {
    if (result.map?.days?.length) return result.map.days;
    return result.schedule.days.map((d) => d.day);
  }, [result.map, result.schedule.days]);

  const stopExtras = useMemo(() => {
    const extras: Record<
      string,
      {
        travelMinutes?: number | null;
        weatherLine?: string | null;
        reason?: string | null;
        bestTime?: string | null;
      }
    > = {};
    for (const day of result.schedule.days) {
      for (const stop of day.stops) {
        const wDay = result.weather_days.find((d) => d.date === day.date);
        const wStop = wDay?.stops.find((s) => s.place_id === stop.place_id);
        const best = result.best_times.find((b) => b.place_id === stop.place_id);
        const why = explanation?.place_reasons.find(
          (p) => p.place_id === stop.place_id,
        );
        extras[stop.place_id] = {
          travelMinutes: stop.travel_from_previous_minutes,
          weatherLine: wStop?.weather
            ? `${wStop.weather.temperature_c.toFixed(0)}°C · Rain ${Math.round(wStop.weather.precipitation_probability * 100)}%`
            : result.weather.available
              ? null
              : "Weather unavailable",
          reason: why?.reason ?? stop.scheduling_reason,
          bestTime:
            best?.recommended_start != null
              ? `${clockFromIso(best.recommended_start)}–${clockFromIso(best.recommended_end)}`
              : null,
        };
      }
    }
    return extras;
  }, [result, explanation]);

  useEffect(() => {
    if (!selection.selectedStopId || !timelineRef.current) return;
    const el = timelineRef.current.querySelector(
      `[data-testid="itinerary-stop-${selection.selectedStopId}"]`,
    );
    if (el && typeof (el as HTMLElement).scrollIntoView === "function") {
      (el as HTMLElement).scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [selection.selectedStopId]);

  if (!result.feasible) {
    return (
      <div className="space-y-4">
        <InfeasiblePanel result={result} />
        <ExcludedPlaces schedule={result.schedule} explanation={explanation} />
      </div>
    );
  }

  return (
    <div className="space-y-4" data-testid="itinerary-result-view">
      <TripSummary result={result} destinationLabel={destinationLabel} />
      <ExplanationPanel
        explanation={explanation}
        onRefresh={onRefreshExplanation}
        busy={explainBusy}
      />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <MapControls
          days={dayNumbers}
          selectedDay={selection.selectedDay}
          onChange={selection.setSelectedDay}
        />
        {!result.weather.available && (
          <p className="text-xs text-amber-200/80">
            Weather unavailable
            {result.weather.reason ? ` — ${result.weather.reason}` : ""}
          </p>
        )}
      </div>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <div className="min-h-[360px] lg:min-h-[520px]">
          <TravelMap
            map={result.map}
            selectedDay={selection.selectedDay}
            selectedStopId={selection.selectedStopId}
            selectedSegmentKey={selection.selectedSegmentKey}
            onSelectStop={selection.selectStop}
            onSelectSegment={selection.selectSegment}
            stopExtras={stopExtras}
          />
        </div>
        <div
          ref={timelineRef}
          className="max-h-[70vh] space-y-4 overflow-y-auto pr-1 lg:max-h-[520px]"
        >
          <ItineraryTimeline
            days={result.schedule.days}
            weatherDays={result.weather_days}
            weatherAvailable={result.weather.available}
            bestTimes={result.best_times}
            map={result.map}
            explanation={explanation}
            selectedDay={selection.selectedDay}
            selectedStopId={selection.selectedStopId}
            expandedStopId={selection.expandedStopId}
            selectedSegmentKey={selection.selectedSegmentKey}
            onSelectStop={selection.selectStop}
            onToggleExpand={selection.toggleExpanded}
            onSelectSegment={selection.selectSegment}
          />
          <ExcludedPlaces schedule={result.schedule} explanation={explanation} />
        </div>
      </div>
    </div>
  );
}

export function ItineraryEmptyState({ onFocusForm }: { onFocusForm?: () => void }) {
  return (
    <div
      className="flex min-h-[240px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/40 px-6 text-center"
      data-testid="itinerary-empty"
    >
      <p className="text-sm text-slate-300">
        Your optimized itinerary will appear here.
      </p>
      <p className="mt-2 max-w-sm text-xs text-slate-500">
        Add places, set dates, then generate a weather-aware schedule. The map
        and timeline render the backend plan — they never recalculate the route.
      </p>
      {onFocusForm && (
        <button
          type="button"
          onClick={onFocusForm}
          className="mt-4 rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500"
        >
          Create itinerary
        </button>
      )}
    </div>
  );
}
