import { useState, type FormEvent } from "react";

import { MultiStopPanel } from "@/components/planner/MultiStopPanel";
import { PreferencePanel } from "@/components/planner/PreferencePanel";
import { PriorityBadge } from "@/components/planner/PriorityBadge";
import { SchedulePanel } from "@/components/planner/SchedulePanel";
import { ShortestPathPanel } from "@/components/planner/ShortestPathPanel";
import { TripPlanPanel } from "@/components/planner/TripPlanPanel";
import { api, formatApiError } from "@/lib/api";
import type { AppliedPreferences } from "@/types/preferences";
import type {
  LocationResponse,
  PlacePriority,
  PlaceResponse,
  SelectedPlace,
} from "@/types/places";

export function PlannerPage() {
  const [destinationQuery, setDestinationQuery] = useState("Chennai");
  const [destination, setDestination] = useState<LocationResponse | null>(null);
  const [searchQuery, setSearchQuery] = useState("historical places");
  const [results, setResults] = useState<PlaceResponse[]>([]);
  const [manualPlace, setManualPlace] = useState("Marina Beach");
  const [selected, setSelected] = useState<SelectedPlace[]>([]);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [appliedPreferences, setAppliedPreferences] =
    useState<AppliedPreferences | null>(null);

  async function handleResolveDestination(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setStatus(null);
    try {
      const location = await api.resolveLocation(destinationQuery);
      setDestination(location);
      setStatus(`Destination resolved: ${location.name}`);
    } catch (err) {
      setError(formatApiError(err, "Failed to resolve destination"));
    } finally {
      setBusy(false);
    }
  }

  async function handleSearch(event: FormEvent) {
    event.preventDefault();
    if (!destination) {
      setError("Resolve a destination first.");
      return;
    }
    setBusy(true);
    setError(null);
    setStatus(null);
    try {
      const response = await api.searchPlaces({
        latitude: destination.latitude,
        longitude: destination.longitude,
        query: searchQuery,
        radius: 15000,
        limit: 20,
      });
      setResults(response.places);
      setStatus(`Found ${response.count} places`);
    } catch (err) {
      setError(formatApiError(err, "Search failed"));
    } finally {
      setBusy(false);
    }
  }

  async function addPlace(place: PlaceResponse, priority: PlacePriority) {
    setSelected((current) => {
      const without = current.filter((item) => item.place.id !== place.id);
      return [...without, { place, priority }];
    });
  }

  async function handleResolveManual(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setStatus(null);
    try {
      const response = await api.resolvePlace({
        query: manualPlace,
        priority: "MUST_VISIT",
      });
      await addPlace(response.place, response.priority ?? "MUST_VISIT");
      setStatus(`Resolved and added: ${response.place.name}`);
    } catch (err) {
      setError(formatApiError(err, "Failed to resolve place"));
    } finally {
      setBusy(false);
    }
  }

  function removeSelected(placeId: string) {
    setSelected((current) => current.filter((item) => item.place.id !== placeId));
  }

  const mustVisit = selected.filter((item) => item.priority === "MUST_VISIT");
  const niceToHave = selected.filter((item) => item.priority === "NICE_TO_HAVE");
  const discovered = selected.filter((item) => item.priority === "DISCOVERED");

  return (
    <section className="mx-auto flex max-w-7xl flex-col gap-8 px-8 py-12">
      <div className="max-w-2xl">
        <h1 className="text-3xl font-semibold tracking-tight text-white">Travel planner</h1>
        <p className="mt-3 text-slate-400">
          Discover places, classify them as{" "}
          <span className="text-rose-300">MUST VISIT</span>,{" "}
          <span className="text-amber-300">NICE TO HAVE</span>, or{" "}
          <span className="text-sky-300">DISCOVERED</span>, then generate an optimized itinerary
          with map and timeline — rendered from the deterministic backend.
        </p>
      </div>

      {(error || status) && (
        <div
          className={`rounded-lg border px-4 py-3 text-sm ${
            error
              ? "border-rose-500/30 bg-rose-500/10 text-rose-200"
              : "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
          }`}
        >
          {error ?? status}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <form
          onSubmit={handleResolveDestination}
          className="rounded-xl border border-slate-800 bg-slate-900/40 p-5"
        >
          <h2 className="text-sm font-semibold text-slate-200">1. Destination</h2>
          <div className="mt-4 flex gap-2">
            <input
              value={destinationQuery}
              onChange={(e) => setDestinationQuery(e.target.value)}
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-brand-500"
              placeholder="Chennai"
            />
            <button
              type="submit"
              disabled={busy}
              className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-500 disabled:opacity-50"
            >
              Resolve
            </button>
          </div>
          {destination && (
            <p className="mt-3 text-xs text-slate-400">
              {destination.name} · {destination.latitude.toFixed(4)}, {destination.longitude.toFixed(4)}{" "}
              · provider: {destination.provider}
            </p>
          )}
        </form>

        <form
          onSubmit={handleResolveManual}
          className="rounded-xl border border-slate-800 bg-slate-900/40 p-5"
        >
          <h2 className="text-sm font-semibold text-slate-200">2. Resolve a place by name</h2>
          <div className="mt-4 flex gap-2">
            <input
              value={manualPlace}
              onChange={(e) => setManualPlace(e.target.value)}
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-brand-500"
              placeholder="Marina Beach"
            />
            <button
              type="submit"
              disabled={busy}
              className="rounded-lg bg-rose-600 px-4 py-2 text-sm font-medium text-white hover:bg-rose-500 disabled:opacity-50"
            >
              Add MUST VISIT
            </button>
          </div>
        </form>
      </div>

      <form
        onSubmit={handleSearch}
        className="rounded-xl border border-slate-800 bg-slate-900/40 p-5"
      >
        <h2 className="text-sm font-semibold text-slate-200">3. Search places</h2>
        <div className="mt-4 flex flex-col gap-2 sm:flex-row">
          <input
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-brand-500"
            placeholder="historical places"
          />
          <button
            type="submit"
            disabled={busy || !destination}
            className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-500 disabled:opacity-50"
          >
            Search
          </button>
        </div>

        <ul className="mt-5 divide-y divide-slate-800">
          {results.map((place) => (
            <li key={place.id} className="flex flex-col gap-3 py-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium text-slate-100">{place.name}</span>
                  <PriorityBadge priority={place.default_priority} />
                </div>
                <p className="mt-1 text-xs text-slate-500">
                  {place.categories.join(" · ")}
                  {place.rating != null ? ` · ★ ${place.rating}` : ""}
                  {place.estimated_visit_duration_minutes
                    ? ` · ${place.estimated_visit_duration_minutes} min`
                    : ""}
                  {` · ${place.indoor_outdoor.toLowerCase()}`}
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => addPlace(place, "MUST_VISIT")}
                  className="rounded-md border border-rose-500/40 px-2.5 py-1 text-xs text-rose-300 hover:bg-rose-500/10"
                >
                  MUST VISIT
                </button>
                <button
                  type="button"
                  onClick={() => addPlace(place, "NICE_TO_HAVE")}
                  className="rounded-md border border-amber-500/40 px-2.5 py-1 text-xs text-amber-300 hover:bg-amber-500/10"
                >
                  NICE TO HAVE
                </button>
                <button
                  type="button"
                  onClick={() => addPlace(place, "DISCOVERED")}
                  className="rounded-md border border-sky-500/40 px-2.5 py-1 text-xs text-sky-300 hover:bg-sky-500/10"
                >
                  DISCOVERED
                </button>
              </div>
            </li>
          ))}
          {results.length === 0 && (
            <li className="py-6 text-sm text-slate-500">No search results yet.</li>
          )}
        </ul>
      </form>

      <div className="grid gap-4 md:grid-cols-3">
        <SelectionColumn
          title="MUST VISIT"
          tone="rose"
          items={mustVisit}
          onRemove={removeSelected}
        />
        <SelectionColumn
          title="NICE TO HAVE"
          tone="amber"
          items={niceToHave}
          onRemove={removeSelected}
        />
        <SelectionColumn
          title="DISCOVERED"
          tone="sky"
          items={discovered}
          onRemove={removeSelected}
        />
      </div>

      <PreferencePanel
        onApply={(prefs) => {
          setAppliedPreferences(prefs);
          setStatus("Structured preferences applied to plan and schedule forms.");
        }}
      />
      <TripPlanPanel selected={selected} appliedPreferences={appliedPreferences} />
      <SchedulePanel
        selected={selected}
        appliedPreferences={appliedPreferences}
        destinationLabel={destination?.name ?? destinationQuery}
      />
      <ShortestPathPanel selected={selected} />
      <MultiStopPanel selected={selected} />
    </section>
  );
}

function SelectionColumn({
  title,
  tone,
  items,
  onRemove,
}: {
  title: string;
  tone: "rose" | "amber" | "sky";
  items: SelectedPlace[];
  onRemove: (id: string) => void;
}) {
  const border =
    tone === "rose"
      ? "border-rose-500/20"
      : tone === "amber"
        ? "border-amber-500/20"
        : "border-sky-500/20";
  const heading =
    tone === "rose"
      ? "text-rose-300"
      : tone === "amber"
        ? "text-amber-300"
        : "text-sky-300";

  return (
    <div className={`rounded-xl border ${border} bg-slate-900/40 p-4`}>
      <h3 className={`text-xs font-semibold uppercase tracking-wider ${heading}`}>{title}</h3>
      <ul className="mt-3 space-y-2">
        {items.map((item) => (
          <li
            key={item.place.id}
            className="flex items-start justify-between gap-2 rounded-lg bg-slate-950/50 px-3 py-2"
          >
            <div>
              <p className="text-sm text-slate-100">{item.place.name}</p>
              <p className="text-xs text-slate-500">{item.place.categories.slice(0, 2).join(", ")}</p>
            </div>
            <button
              type="button"
              onClick={() => onRemove(item.place.id)}
              className="text-xs text-slate-500 hover:text-slate-300"
            >
              Remove
            </button>
          </li>
        ))}
        {items.length === 0 && <li className="text-xs text-slate-600">None selected</li>}
      </ul>
    </div>
  );
}
