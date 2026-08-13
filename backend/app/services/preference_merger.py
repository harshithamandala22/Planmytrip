"""Merge explicit user input over LLM-inferred preferences over defaults.

Precedence: EXPLICIT > LLM > DEFAULT
"""

from __future__ import annotations

from app.domain.llm_preferences import (
    FieldProvenance,
    IndoorOutdoorPreference,
    MergedPlannerInputs,
    PreferenceSource,
    SensitivityLevel,
)
from app.domain.planning import TripConstraints, TripObjective
from app.services.constraint_translator import TranslatedConstraints


def _pick(
    *,
    explicit: object,
    llm: object,
    default: object,
    empty_explicit: object = None,
) -> tuple[object, PreferenceSource]:
    if (
        explicit is not empty_explicit
        and explicit is not None
        and explicit != ""
        and explicit != ()
        and explicit != []
    ):
        return explicit, PreferenceSource.EXPLICIT
    if llm is not None and llm != () and llm != []:
        return llm, PreferenceSource.LLM
    return default, PreferenceSource.DEFAULT


def merge_planner_inputs(
    *,
    explicit_interests: list[str] | None,
    explicit_objective: TripObjective | None,
    explicit_constraints: TripConstraints,
    explicit_preferred_hours: list[str] | None = None,
    explicit_avoided_hours: list[str] | None = None,
    explicit_break_every_minutes: int | None = None,
    explicit_rain_sensitivity: SensitivityLevel | None = None,
    explicit_heat_sensitivity: SensitivityLevel | None = None,
    translated: TranslatedConstraints | None,
    default_objective: TripObjective = TripObjective.BALANCED,
    default_break_every_minutes: int | None = None,
) -> MergedPlannerInputs:
    llm = translated
    provenance: dict[str, FieldProvenance] = {}

    interests_val, interests_src = _pick(
        explicit=tuple(explicit_interests or ()),
        llm=llm.interests if llm else (),
        default=(),
        empty_explicit=(),
    )
    provenance["interests"] = FieldProvenance(interests_val, interests_src)

    # Objective: treat BALANCED as "unset" only when caller marks it so via None
    obj_explicit = explicit_objective
    obj_val, obj_src = _pick(
        explicit=obj_explicit,
        llm=llm.objective if llm else None,
        default=default_objective,
    )
    provenance["objective"] = FieldProvenance(obj_val, obj_src)

    def merge_constraint_field(
        name: str,
        explicit_value: object,
        llm_value: object,
        default: object = None,
    ) -> object:
        value, source = _pick(explicit=explicit_value, llm=llm_value, default=default)
        provenance[name] = FieldProvenance(value, source)
        return value

    ec = explicit_constraints
    lc = llm.constraints if llm else TripConstraints()

    max_budget = merge_constraint_field("max_budget", ec.max_budget, lc.max_budget)
    max_attractions = merge_constraint_field(
        "max_attractions", ec.max_attractions, lc.max_attractions
    )
    min_attractions = merge_constraint_field(
        "min_attractions", ec.min_attractions, lc.min_attractions
    )
    max_visit = merge_constraint_field(
        "max_visit_duration_minutes",
        ec.max_visit_duration_minutes,
        lc.max_visit_duration_minutes,
    )
    max_travel = merge_constraint_field(
        "max_total_travel_time_minutes",
        ec.max_total_travel_time_minutes,
        lc.max_total_travel_time_minutes,
    )
    max_dist = merge_constraint_field(
        "max_total_distance_km",
        ec.max_total_distance_km,
        lc.max_total_distance_km,
    )
    max_daily_travel = merge_constraint_field(
        "max_daily_travel_time_minutes",
        ec.max_daily_travel_time_minutes,
        lc.max_daily_travel_time_minutes,
    )
    max_daily_dist = merge_constraint_field(
        "max_daily_distance_km",
        ec.max_daily_distance_km,
        lc.max_daily_distance_km,
    )

    pref_hours_e = tuple(explicit_preferred_hours or ()) or ec.preferred_hours
    avoid_hours_e = tuple(explicit_avoided_hours or ()) or ec.avoided_hours
    preferred_hours, pref_src = _pick(
        explicit=pref_hours_e,
        llm=llm.preferred_hours if llm else (),
        default=(),
        empty_explicit=(),
    )
    avoided_hours, avoid_src = _pick(
        explicit=avoid_hours_e,
        llm=llm.avoided_hours if llm else (),
        default=(),
        empty_explicit=(),
    )
    provenance["preferred_hours"] = FieldProvenance(preferred_hours, pref_src)
    provenance["avoided_hours"] = FieldProvenance(avoided_hours, avoid_src)

    indoor_e = ec.indoor_outdoor_preference
    indoor_l = (
        llm.preferences.indoor_outdoor_preference.value
        if llm and llm.preferences.indoor_outdoor_preference
        else None
    )
    indoor, indoor_src = _pick(explicit=indoor_e, llm=indoor_l, default=None)
    provenance["indoor_outdoor_preference"] = FieldProvenance(indoor, indoor_src)

    break_every, break_src = _pick(
        explicit=explicit_break_every_minutes,
        llm=llm.break_every_minutes if llm else None,
        default=default_break_every_minutes,
    )
    provenance["break_every_minutes"] = FieldProvenance(break_every, break_src)

    rain, rain_src = _pick(
        explicit=explicit_rain_sensitivity,
        llm=llm.preferences.rain_sensitivity if llm else None,
        default=None,
    )
    heat, heat_src = _pick(
        explicit=explicit_heat_sensitivity,
        llm=llm.preferences.heat_sensitivity if llm else None,
        default=None,
    )
    provenance["rain_sensitivity"] = FieldProvenance(rain, rain_src)
    provenance["heat_sensitivity"] = FieldProvenance(heat, heat_src)

    constraints = TripConstraints(
        max_budget=max_budget if isinstance(max_budget, (int, float)) or max_budget is None else None,
        max_attractions=max_attractions if isinstance(max_attractions, int) or max_attractions is None else None,
        min_attractions=min_attractions if isinstance(min_attractions, int) or min_attractions is None else None,
        max_visit_duration_minutes=(
            max_visit if isinstance(max_visit, int) or max_visit is None else None
        ),
        max_total_travel_time_minutes=(
            float(max_travel) if isinstance(max_travel, (int, float)) else None
        ),
        max_total_distance_km=(
            float(max_dist) if isinstance(max_dist, (int, float)) else None
        ),
        max_daily_travel_time_minutes=(
            float(max_daily_travel)
            if isinstance(max_daily_travel, (int, float))
            else None
        ),
        max_daily_distance_km=(
            float(max_daily_dist) if isinstance(max_daily_dist, (int, float)) else None
        ),
        preferred_hours=tuple(preferred_hours) if isinstance(preferred_hours, tuple) else (),
        avoided_hours=tuple(avoided_hours) if isinstance(avoided_hours, tuple) else (),
        indoor_outdoor_preference=str(indoor) if indoor is not None else None,
    )

    indoor_enum: IndoorOutdoorPreference | None = None
    if indoor is not None:
        try:
            indoor_enum = IndoorOutdoorPreference(str(indoor))
        except ValueError:
            indoor_enum = None

    return MergedPlannerInputs(
        interests=tuple(interests_val) if isinstance(interests_val, tuple) else (),
        objective=TripObjective(str(obj_val)),
        constraints=constraints,
        preferred_hours=tuple(preferred_hours) if isinstance(preferred_hours, tuple) else (),
        avoided_hours=tuple(avoided_hours) if isinstance(avoided_hours, tuple) else (),
        break_every_minutes=int(break_every) if isinstance(break_every, int) else None,
        rain_sensitivity=rain if isinstance(rain, SensitivityLevel) else None,
        heat_sensitivity=heat if isinstance(heat, SensitivityLevel) else None,
        indoor_outdoor_preference=indoor_enum,
        provenance=provenance,
        llm_preferences=llm.preferences if llm else None,
    )


def provenance_as_dict(merged: MergedPlannerInputs) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for key, field in merged.provenance.items():
        out[key] = {"value": _jsonable(field.value), "source": field.source.value}
    return out


def _jsonable(value: object) -> object:
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "value"):
        return value.value
    return value
