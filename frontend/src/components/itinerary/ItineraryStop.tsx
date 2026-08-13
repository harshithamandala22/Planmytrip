import { PriorityBadge } from "@/components/planner/PriorityBadge";
import {
  clockFromIso,
  circledSequence,
  formatMinutes,
} from "@/lib/format";
import type { PlaceExplanation } from "@/types/explanation";
import type { PlacePriority } from "@/types/places";
import type { TimelineItem } from "@/types/schedule";
import type { WeatherAwareScheduleResponse } from "@/types/weather";

type StopWeather =
  WeatherAwareScheduleResponse["weather_days"][number]["stops"][number];
type BestTime = WeatherAwareScheduleResponse["best_times"][number];

export function ItineraryStopCard({
  item,
  sequence,
  selected,
  expanded,
  onSelect,
  onToggleExpand,
  stopWeather,
  bestTime,
  placeWhy,
}: {
  item: TimelineItem;
  sequence: number;
  selected: boolean;
  expanded: boolean;
  onSelect: () => void;
  onToggleExpand: () => void;
  stopWeather?: StopWeather;
  bestTime?: BestTime;
  placeWhy?: PlaceExplanation;
}) {
  const weather = stopWeather?.weather;
  const suitability =
    stopWeather?.weather_suitability != null
      ? stopWeather.weather_suitability >= 0.66
        ? "GOOD"
        : stopWeather.weather_suitability >= 0.4
          ? "FAIR"
          : "LOW"
      : stopWeather?.reasons?.[0]
        ? null
        : weather
          ? null
          : null;

  return (
    <article
      data-testid={`itinerary-stop-${item.place_id ?? item.label}`}
      data-selected={selected ? "true" : "false"}
      className={`rounded-lg border px-3 py-2.5 transition ${
        selected
          ? "border-sky-400/50 bg-sky-500/10"
          : "border-slate-800 bg-slate-950/40 hover:border-slate-700"
      }`}
    >
      <button
        type="button"
        className="flex w-full gap-3 text-left"
        onClick={onSelect}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onSelect();
          }
        }}
      >
        <span className="w-12 shrink-0 font-mono text-xs text-slate-500">
          {clockFromIso(item.start)}
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-medium text-slate-100">
              <span className="mr-1.5 text-sky-300/90">
                {circledSequence(sequence)}
              </span>
              {item.place_name ?? item.label}
            </span>
            {item.priority && (
              <PriorityBadge priority={item.priority as PlacePriority} />
            )}
            {stopWeather?.rescheduled && (
              <span className="text-[10px] uppercase tracking-wide text-sky-400">
                weather-adjusted
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-500">
            {clockFromIso(item.start)}–{clockFromIso(item.end)}
            {item.visit_duration_minutes != null
              ? ` · ${formatMinutes(item.visit_duration_minutes)}`
              : ""}
          </p>
          {weather && (
            <p className="mt-1 text-xs text-slate-400">
              {weather.temperature_c.toFixed(0)}°C · Feels{" "}
              {weather.feels_like_c.toFixed(0)}°C · Rain{" "}
              {Math.round(weather.precipitation_probability * 100)}%
              {suitability ? ` · ${suitability}` : ""}
            </p>
          )}
          {!weather && stopWeather && (
            <p className="mt-1 text-xs text-slate-600">Weather unavailable</p>
          )}
        </div>
      </button>

      <button
        type="button"
        className="mt-2 text-xs text-sky-400 hover:text-sky-300"
        onClick={onToggleExpand}
        aria-expanded={expanded}
      >
        {expanded ? "Hide details" : "Details"}
      </button>

      {expanded && (
        <div className="mt-3 space-y-3 border-t border-slate-800 pt-3 text-xs text-slate-400">
          {item.priority === "MUST_VISIT" && (
            <p className="text-rose-300/90">★ MUST VISIT</p>
          )}
          {weather && (
            <div>
              <p className="font-medium text-slate-300">Weather</p>
              <p>
                {weather.temperature_c.toFixed(0)}°C · Feels like{" "}
                {weather.feels_like_c.toFixed(0)}°C
              </p>
              <p>
                {Math.round(weather.precipitation_probability * 100)}% rain ·{" "}
                {weather.weather_condition}
              </p>
              {stopWeather?.weather_suitability != null && (
                <p>
                  Suitability:{" "}
                  {Math.round(stopWeather.weather_suitability * 100)}/100
                  {suitability ? ` (${suitability})` : ""}
                </p>
              )}
            </div>
          )}
          {placeWhy && (
            <div>
              <p className="font-medium text-slate-300">Why here?</p>
              <p className="mt-1 text-slate-400">{placeWhy.reason}</p>
              {placeWhy.bullets.length > 0 && (
                <ul className="mt-1 list-disc space-y-0.5 pl-4">
                  {placeWhy.bullets.map((b) => (
                    <li key={b}>{b}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
          {bestTime && (
            <div>
              <p className="font-medium text-slate-300">Best time</p>
              <p className="mt-1">
                Recommended{" "}
                {bestTime.recommended_start
                  ? `${clockFromIso(bestTime.recommended_start)}–${clockFromIso(bestTime.recommended_end)}`
                  : "n/a"}
              </p>
              {bestTime.alternatives[0] && (
                <p>
                  Alternative {clockFromIso(bestTime.alternatives[0].start)}–
                  {clockFromIso(bestTime.alternatives[0].end)}
                </p>
              )}
              {bestTime.avoid[0] && (
                <p>
                  Avoid {clockFromIso(bestTime.avoid[0].start)}–
                  {clockFromIso(bestTime.avoid[0].end)}
                </p>
              )}
            </div>
          )}
          {item.details && (
            <p>
              <span className="text-slate-500">Note: </span>
              {item.details}
            </p>
          )}
          {stopWeather?.reasons?.[0] && <p>{stopWeather.reasons[0]}</p>}
        </div>
      )}
    </article>
  );
}
