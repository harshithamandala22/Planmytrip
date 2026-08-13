import { useState, type FormEvent } from "react";

import { api, formatApiError } from "@/lib/api";
import type {
  AppliedPreferences,
  ExtractedPreferences,
  SensitivityLevel,
  TravelPace,
  WalkingTolerance,
} from "@/types/preferences";
import type { TripObjective } from "@/types/trips";

const PLACEHOLDER =
  "I want a relaxed trip with my parents. I love history and food. Avoid too much walking and avoid outdoor activities between 12 PM and 4 PM.";

const INTEREST_OPTIONS = [
  "HISTORY",
  "BEACH",
  "FOOD",
  "CULTURE",
  "NATURE",
  "MUSEUM",
  "TEMPLE",
  "FAMILY",
] as const;

type Props = {
  onApply: (prefs: AppliedPreferences) => void;
};

export function PreferencePanel({ onApply }: Props) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [draft, setDraft] = useState<ExtractedPreferences | null>(null);
  const [understood, setUnderstood] = useState(false);

  async function handleUnderstand(event: FormEvent) {
    event.preventDefault();
    if (!text.trim()) {
      setError("Describe your preferences first.");
      return;
    }
    setBusy(true);
    setError(null);
    setUnavailable(false);
    setUnderstood(false);
    try {
      const response = await api.parseConstraints(text.trim());
      if (!response.llm_available || !response.preferences) {
        setUnavailable(true);
        setDraft(null);
        setError(
          response.message ??
            "AI preference extraction unavailable. You can still configure your preferences manually.",
        );
        return;
      }
      setDraft({ ...response.preferences });
      setUnderstood(true);
    } catch (err) {
      setUnavailable(true);
      setError(formatApiError(err, "Preference extraction failed"));
    } finally {
      setBusy(false);
    }
  }

  function toggleInterest(token: string) {
    if (!draft) return;
    const has = draft.interests.includes(token);
    setDraft({
      ...draft,
      interests: has
        ? draft.interests.filter((i) => i !== token)
        : [...draft.interests, token],
    });
  }

  function handleApply() {
    if (!draft) return;
    const avoided = [
      ...draft.avoided_hours.map((w) => `${w.start}-${w.end}`),
      ...draft.avoid_outdoor.map((w) => `${w.start}-${w.end}`),
    ];
    const uniqueAvoided = [...new Set(avoided)];
    const preferred = draft.preferred_hours.map((w) => `${w.start}-${w.end}`);
    const objective: TripObjective =
      draft.objective ??
      (draft.travel_pace === "RELAXED"
        ? "RELAXED"
        : draft.travel_pace === "PACKED"
          ? "MAXIMUM_EXPERIENCES"
          : "BALANCED");

    onApply({
      interests: draft.interests,
      objective,
      max_attractions: draft.max_attractions,
      max_budget: draft.max_budget,
      max_daily_travel_time_minutes: draft.max_daily_travel_time_minutes,
      preferred_hours: preferred,
      avoided_hours: uniqueAvoided,
      walking_tolerance: draft.walking_tolerance,
      travel_pace: draft.travel_pace,
      rain_sensitivity: draft.rain_sensitivity,
      heat_sensitivity: draft.heat_sensitivity,
      indoor_outdoor_preference: draft.indoor_outdoor_preference,
      break_every_minutes:
        draft.break_frequency === "HIGH"
          ? 120
          : draft.break_frequency === "LOW"
            ? 240
            : null,
    });
  }

  const summaryBits: string[] = [];
  if (draft) {
    for (const i of draft.interests) summaryBits.push(titleCase(i));
    if (draft.travel_pace === "RELAXED" || draft.objective === "RELAXED") {
      summaryBits.push("Relaxed pace");
    }
    if (draft.walking_tolerance === "LOW") summaryBits.push("Low walking");
    for (const w of draft.avoid_outdoor) {
      summaryBits.push(`Avoid outdoor ${w.start}–${w.end}`);
    }
    if (draft.rain_sensitivity) {
      summaryBits.push(`${titleCase(draft.rain_sensitivity)} rain sensitivity`);
    }
    if (draft.heat_sensitivity) {
      summaryBits.push(`${titleCase(draft.heat_sensitivity)} heat sensitivity`);
    }
    if (draft.max_budget != null) summaryBits.push(`Budget ≤ ${draft.max_budget}`);
  }

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5">
      <div>
        <h2 className="text-sm font-semibold text-slate-200">Describe your preferences</h2>
        <p className="mt-1 text-xs text-slate-500">
          Natural language is interpreted into structured constraints. The deterministic planner
          still selects places, routes, and schedules — the LLM never builds the itinerary.
        </p>
      </div>

      <form onSubmit={handleUnderstand} className="mt-4 space-y-3">
        <label className="block text-xs text-slate-400">
          Tell us about your trip
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={4}
            placeholder={PLACEHOLDER}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600"
          />
        </label>
        <button
          type="submit"
          disabled={busy}
          className="rounded-lg bg-teal-600 px-4 py-2 text-sm font-medium text-white hover:bg-teal-500 disabled:opacity-50"
        >
          {busy ? "Understanding…" : "Understand Preferences"}
        </button>
      </form>

      {unavailable && (
        <p className="mt-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
          AI preference extraction unavailable. You can still configure your preferences manually.
        </p>
      )}
      {error && !unavailable && <p className="mt-3 text-xs text-rose-300">{error}</p>}

      {understood && draft && (
        <div className="mt-5 space-y-4 border-t border-slate-800 pt-4">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              We understood
            </h3>
            <ul className="mt-2 flex flex-wrap gap-2">
              {summaryBits.length === 0 && (
                <li className="text-xs text-slate-500">No clear preferences extracted.</li>
              )}
              {summaryBits.map((bit) => (
                <li
                  key={bit}
                  className="rounded-md border border-teal-500/30 bg-teal-500/10 px-2 py-1 text-xs text-teal-100"
                >
                  ✓ {bit}
                </li>
              ))}
            </ul>
          </div>

          <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            <fieldset className="text-xs text-slate-400">
              <legend className="mb-1">Interests</legend>
              <div className="flex flex-wrap gap-1.5">
                {INTEREST_OPTIONS.map((token) => {
                  const active = draft.interests.includes(token);
                  return (
                    <button
                      key={token}
                      type="button"
                      onClick={() => toggleInterest(token)}
                      className={
                        active
                          ? "rounded-md bg-teal-600/80 px-2 py-1 text-white"
                          : "rounded-md border border-slate-700 px-2 py-1 text-slate-300"
                      }
                    >
                      {titleCase(token)}
                    </button>
                  );
                })}
              </div>
            </fieldset>

            <label className="text-xs text-slate-400">
              Walking
              <select
                value={draft.walking_tolerance ?? ""}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    walking_tolerance: (e.target.value || null) as WalkingTolerance | null,
                  })
                }
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                <option value="">—</option>
                <option value="LOW">Low</option>
                <option value="MEDIUM">Medium</option>
                <option value="HIGH">High</option>
              </select>
            </label>

            <label className="text-xs text-slate-400">
              Travel pace
              <select
                value={draft.travel_pace ?? ""}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    travel_pace: (e.target.value || null) as TravelPace | null,
                  })
                }
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                <option value="">—</option>
                <option value="RELAXED">Relaxed</option>
                <option value="MODERATE">Moderate</option>
                <option value="PACKED">Packed</option>
              </select>
            </label>

            <label className="text-xs text-slate-400">
              Avoid outdoor (HH:MM-HH:MM)
              <input
                value={
                  draft.avoid_outdoor[0]
                    ? `${draft.avoid_outdoor[0].start}-${draft.avoid_outdoor[0].end}`
                    : ""
                }
                onChange={(e) => {
                  const raw = e.target.value.trim();
                  if (!raw) {
                    setDraft({ ...draft, avoid_outdoor: [] });
                    return;
                  }
                  const [start, end] = raw.split("-");
                  if (start && end) {
                    setDraft({
                      ...draft,
                      avoid_outdoor: [{ start: start.trim(), end: end.trim() }],
                    });
                  }
                }}
                placeholder="12:00-16:00"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              />
            </label>

            <label className="text-xs text-slate-400">
              Rain sensitivity
              <select
                value={draft.rain_sensitivity ?? ""}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    rain_sensitivity: (e.target.value || null) as SensitivityLevel | null,
                  })
                }
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                <option value="">—</option>
                <option value="LOW">Low</option>
                <option value="MEDIUM">Medium</option>
                <option value="HIGH">High</option>
              </select>
            </label>

            <label className="text-xs text-slate-400">
              Heat sensitivity
              <select
                value={draft.heat_sensitivity ?? ""}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    heat_sensitivity: (e.target.value || null) as SensitivityLevel | null,
                  })
                }
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              >
                <option value="">—</option>
                <option value="LOW">Low</option>
                <option value="MEDIUM">Medium</option>
                <option value="HIGH">High</option>
              </select>
            </label>
          </div>

          <button
            type="button"
            onClick={handleApply}
            className="rounded-lg border border-teal-500/50 bg-teal-500/10 px-4 py-2 text-sm font-medium text-teal-100 hover:bg-teal-500/20"
          >
            Apply Preferences
          </button>
        </div>
      )}
    </section>
  );
}

function titleCase(value: string): string {
  return value
    .toLowerCase()
    .split(/[_\s]+/)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}
