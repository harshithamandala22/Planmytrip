import { useCallback, useMemo, useState } from "react";

import type { DayFilter } from "@/types/map";

export interface ItinerarySelectionState {
  selectedDay: DayFilter;
  selectedStopId: string | null;
  expandedStopId: string | null;
  selectedSegmentKey: string | null;
  setSelectedDay: (day: DayFilter) => void;
  selectStop: (placeId: string | null) => void;
  toggleExpanded: (placeId: string) => void;
  selectSegment: (key: string | null) => void;
}

export function useItinerarySelection(
  initialDay: DayFilter = "all",
): ItinerarySelectionState {
  const [selectedDay, setSelectedDayState] = useState<DayFilter>(initialDay);
  const [selectedStopId, setSelectedStopId] = useState<string | null>(null);
  const [expandedStopId, setExpandedStopId] = useState<string | null>(null);
  const [selectedSegmentKey, setSelectedSegmentKey] = useState<string | null>(null);

  const setSelectedDay = useCallback((day: DayFilter) => {
    setSelectedDayState(day);
    setSelectedStopId(null);
    setExpandedStopId(null);
    setSelectedSegmentKey(null);
  }, []);

  const selectStop = useCallback((placeId: string | null) => {
    setSelectedStopId(placeId);
    setSelectedSegmentKey(null);
  }, []);

  const toggleExpanded = useCallback((placeId: string) => {
    setExpandedStopId((cur) => (cur === placeId ? null : placeId));
    setSelectedStopId(placeId);
  }, []);

  const selectSegment = useCallback((key: string | null) => {
    setSelectedSegmentKey(key);
  }, []);

  return useMemo(
    () => ({
      selectedDay,
      selectedStopId,
      expandedStopId,
      selectedSegmentKey,
      setSelectedDay,
      selectStop,
      toggleExpanded,
      selectSegment,
    }),
    [
      selectedDay,
      selectedStopId,
      expandedStopId,
      selectedSegmentKey,
      setSelectedDay,
      selectStop,
      toggleExpanded,
      selectSegment,
    ],
  );
}
