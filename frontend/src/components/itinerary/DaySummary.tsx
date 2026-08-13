import {
  formatCostInr,
  formatMinutes,
  suitabilityLabel,
} from "@/lib/format";
import type { ItineraryDay } from "@/types/schedule";
import type { WeatherAwareScheduleResponse } from "@/types/weather";

export function DaySummary({
  day,
  weather,
  weatherAvailable,
}: {
  day: ItineraryDay;
  weather: WeatherAwareScheduleResponse["weather_days"][number] | undefined;
  weatherAvailable: boolean;
}) {
  return (
    <header className="mb-4 border-b border-slate-800/80 pb-3" data-testid={`day-summary-${day.day}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold uppercase tracking-[0.14em] text-slate-200">
          Day {day.day}
          <span className="ml-2 font-normal normal-case tracking-normal text-slate-500">
            {day.date}
          </span>
        </h3>
        {weatherAvailable && weather ? (
          <p className="text-xs text-sky-300/90">
            {weather.min_temperature_c != null && weather.max_temperature_c != null
              ? `${weather.min_temperature_c.toFixed(0)}–${weather.max_temperature_c.toFixed(0)}°C`
              : "Weather"}
            {weather.precipitation_probability != null
              ? ` · ${Math.round(weather.precipitation_probability * 100)}% rain`
              : ""}
            {" · "}
            Outdoor: {suitabilityLabel(weather.outdoor_suitability)}
          </p>
        ) : (
          <p className="text-xs text-slate-500">Weather unavailable</p>
        )}
      </div>
      <p className="mt-2 text-xs text-slate-400">
        {day.stops.length} {day.stops.length === 1 ? "stop" : "stops"} ·{" "}
        {formatMinutes(day.visit_time_minutes)} sightseeing ·{" "}
        {formatMinutes(day.travel_time_minutes)} travel ·{" "}
        {formatCostInr(day.cost)} estimated cost
      </p>
    </header>
  );
}
