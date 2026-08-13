import { BreakBlock } from "@/components/itinerary/BreakBlock";
import { DaySummary } from "@/components/itinerary/DaySummary";
import { ItineraryStopCard } from "@/components/itinerary/ItineraryStop";
import { MealBlock } from "@/components/itinerary/MealBlock";
import { TravelSegmentBlock } from "@/components/itinerary/TravelSegment";
import { segmentKey } from "@/lib/map/segmentKey";
import type { TripExplanationResponse } from "@/types/explanation";
import type { DayFilter, MapItinerary } from "@/types/map";
import type { ItineraryDay } from "@/types/schedule";
import type { WeatherAwareScheduleResponse } from "@/types/weather";

export function ItineraryTimeline({
  days,
  weatherDays,
  weatherAvailable,
  bestTimes,
  map,
  explanation,
  selectedDay,
  selectedStopId,
  expandedStopId,
  selectedSegmentKey,
  onSelectStop,
  onToggleExpand,
  onSelectSegment,
}: {
  days: ItineraryDay[];
  weatherDays: WeatherAwareScheduleResponse["weather_days"];
  weatherAvailable: boolean;
  bestTimes: WeatherAwareScheduleResponse["best_times"];
  map?: MapItinerary | null;
  explanation?: TripExplanationResponse | null;
  selectedDay: DayFilter;
  selectedStopId: string | null;
  expandedStopId: string | null;
  selectedSegmentKey: string | null;
  onSelectStop: (placeId: string) => void;
  onToggleExpand: (placeId: string) => void;
  onSelectSegment: (key: string) => void;
}) {
  const visibleDays =
    selectedDay === "all" ? days : days.filter((d) => d.day === selectedDay);

  return (
    <div className="space-y-6" data-testid="itinerary-timeline">
      {visibleDays.map((day) => {
        const weatherDay = weatherDays.find((d) => d.date === day.date);
        let stopSeq = 0;
        return (
          <section
            key={day.day}
            className="rounded-xl border border-slate-800 bg-slate-900/40 p-4"
            data-testid={`itinerary-day-${day.day}`}
          >
            <DaySummary
              day={day}
              weather={weatherDay}
              weatherAvailable={weatherAvailable}
            />
            <div className="space-y-2">
              {day.timeline.map((item, idx) => {
                if (item.kind === "TRAVEL") {
                  const fromId =
                    day.timeline
                      .slice(0, idx)
                      .reverse()
                      .find((t) => t.kind === "STOP" && t.place_id)?.place_id ??
                    "";
                  const toId =
                    day.timeline
                      .slice(idx + 1)
                      .find((t) => t.kind === "STOP" && t.place_id)?.place_id ??
                    "";
                  const mapSeg = map?.segments.find(
                    (s) =>
                      s.day === day.day &&
                      s.from_place_id === fromId &&
                      s.to_place_id === toId,
                  );
                  const key = mapSeg
                    ? segmentKey(mapSeg)
                    : `travel-${day.day}-${idx}`;
                  return (
                    <TravelSegmentBlock
                      key={`${day.day}-travel-${idx}`}
                      minutes={item.travel_minutes}
                      distanceKm={item.distance_km ?? mapSeg?.distance_km}
                      travelMode={mapSeg?.travel_mode ?? "DRIVING"}
                      selected={selectedSegmentKey === key}
                      segmentKey={key}
                      onSelect={() => onSelectSegment(key)}
                    />
                  );
                }
                if (item.kind === "MEAL") {
                  return <MealBlock key={`${day.day}-meal-${idx}`} item={item} />;
                }
                if (item.kind === "BREAK" || item.kind === "WAIT") {
                  return (
                    <BreakBlock key={`${day.day}-break-${idx}`} item={item} />
                  );
                }
                if (item.kind === "STOP" && item.place_id) {
                  stopSeq += 1;
                  const stopWeather = weatherDay?.stops.find(
                    (s) => s.place_id === item.place_id,
                  );
                  const placeWhy = explanation?.place_reasons.find(
                    (p) => p.place_id === item.place_id,
                  );
                  const bestTime = bestTimes.find(
                    (b) => b.place_id === item.place_id,
                  );
                  return (
                    <ItineraryStopCard
                      key={`${day.day}-stop-${item.place_id}`}
                      item={item}
                      sequence={stopSeq}
                      selected={selectedStopId === item.place_id}
                      expanded={expandedStopId === item.place_id}
                      onSelect={() => onSelectStop(item.place_id!)}
                      onToggleExpand={() => onToggleExpand(item.place_id!)}
                      stopWeather={stopWeather}
                      bestTime={bestTime}
                      placeWhy={placeWhy}
                    />
                  );
                }
                return null;
              })}
            </div>
          </section>
        );
      })}
    </div>
  );
}
