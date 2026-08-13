"""Build map presentation models from a scheduled itinerary + place coords."""

from __future__ import annotations

from app.domain.enums import TravelMode
from app.domain.geo import Coordinates
from app.domain.geo_path import GeometrySource, interpolate_path
from app.domain.itinerary import ScheduledItinerary
from app.domain.map_itinerary import MapItinerary, MapMarker, MapRouteSegment
from app.domain.place import Place
from app.domain.route import RouteMatrix
from app.domain.weather import WeatherAwareScheduleResult


def build_map_itinerary(
    itinerary: ScheduledItinerary,
    places_by_id: dict[str, Place],
    *,
    route_matrix: RouteMatrix | None = None,
    weather: WeatherAwareScheduleResult | None = None,
) -> MapItinerary:
    markers: list[MapMarker] = []
    segments: list[MapRouteSegment] = []
    day_numbers: list[int] = []
    lats: list[float] = []
    lons: list[float] = []
    any_provider_geom = False
    any_demo_geom = False

    weather_scores: dict[str, tuple[float | None, str | None]] = {}
    if weather is not None:
        for weather_day in weather.days:
            label = weather_day.outdoor_suitability.value
            for w_stop in weather_day.stops:
                weather_scores[w_stop.place_id] = (w_stop.visit_score, label)

    for itinerary_day in itinerary.days:
        day_numbers.append(itinerary_day.day_number)
        prev_place: Place | None = None
        prev_stop_id: str | None = None
        prev_stop_name: str | None = None
        seq = 0
        for stop in itinerary_day.stops:
            place = _resolve_place(places_by_id, stop.place_id)
            if place is None:
                continue
            seq += 1
            w_score, w_label = weather_scores.get(stop.place_id, (None, None))
            markers.append(
                MapMarker(
                    place_id=stop.place_id,
                    place_name=stop.place_name,
                    latitude=place.latitude,
                    longitude=place.longitude,
                    day=itinerary_day.day_number,
                    sequence=seq,
                    priority=stop.priority.value
                    if hasattr(stop.priority, "value")
                    else str(stop.priority),
                    scheduled_start=stop.arrival.isoformat(timespec="minutes"),
                    scheduled_end=stop.departure.isoformat(timespec="minutes"),
                    visit_duration_minutes=stop.visit_duration_minutes,
                    weather_suitability=w_score,
                    outdoor_suitability_label=w_label,
                )
            )
            lats.append(place.latitude)
            lons.append(place.longitude)

            if prev_place is not None and prev_stop_id is not None:
                leg = None
                if route_matrix is not None:
                    leg = route_matrix.leg(str(prev_place.id), str(place.id))
                    if leg is None:
                        leg = route_matrix.leg(
                            prev_place.provider_place_id, place.provider_place_id
                        )
                    if leg is None:
                        leg = route_matrix.leg(prev_stop_id, stop.place_id)
                geometry: tuple[tuple[float, float], ...] = ()
                source = GeometrySource.NONE.value
                if leg is not None and leg.geometry:
                    geometry = leg.geometry
                    source = leg.geometry_source or GeometrySource.PROVIDER.value
                else:
                    geometry = interpolate_path(
                        Coordinates(
                            latitude=prev_place.latitude,
                            longitude=prev_place.longitude,
                        ),
                        Coordinates(
                            latitude=place.latitude,
                            longitude=place.longitude,
                        ),
                    )
                    source = GeometrySource.DEMO_SYNTHETIC.value

                if source == GeometrySource.PROVIDER.value:
                    any_provider_geom = True
                if source == GeometrySource.DEMO_SYNTHETIC.value:
                    any_demo_geom = True

                segments.append(
                    MapRouteSegment(
                        day=itinerary_day.day_number,
                        sequence=seq - 1,
                        from_place_id=prev_stop_id,
                        to_place_id=stop.place_id,
                        from_name=prev_stop_name or prev_place.name,
                        to_name=stop.place_name,
                        distance_km=float(
                            stop.distance_from_previous_km
                            if stop.distance_from_previous_km
                            else (leg.distance_km if leg else 0.0)
                        ),
                        duration_minutes=float(
                            stop.travel_from_previous_minutes
                            if stop.travel_from_previous_minutes
                            else (leg.travel_time_minutes if leg else 0.0)
                        ),
                        travel_mode=(
                            leg.travel_mode.value
                            if leg is not None
                            else TravelMode.DRIVING.value
                        ),
                        geometry=geometry,
                        geometry_source=source,
                    )
                )
            prev_place = place
            prev_stop_id = stop.place_id
            prev_stop_name = stop.place_name

    bounds = None
    if lats and lons:
        bounds = (min(lats), min(lons), max(lats), max(lons))

    return MapItinerary(
        markers=tuple(markers),
        segments=tuple(segments),
        days=tuple(sorted(set(day_numbers))),
        bounds=bounds,
        geometry_available=bool(segments) and any(bool(s.geometry) for s in segments),
        is_demo_geometry=any_demo_geom and not any_provider_geom,
    )


def _resolve_place(index: dict[str, Place], ref: str) -> Place | None:
    place = index.get(ref)
    if place is not None:
        return place
    for p in index.values():
        if str(p.id) == ref or p.provider_place_id == ref:
            return p
    return None
