"""Walk-forward fold generation.

Folds are strictly chronological: train end < validation start < test start
(or train end < test start when validation is disabled).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """One train / optional validation / test split."""

    fold_id: int
    train_start: int
    train_end: int
    val_start: int | None
    val_end: int | None
    test_start: int
    test_end: int
    train_start_label: str
    train_end_label: str
    val_start_label: str | None
    val_end_label: str | None
    test_start_label: str | None
    test_end_label: str | None
    scheme: str = "sliding"

    @property
    def train_slice(self) -> slice:
        return slice(self.train_start, self.train_end)

    @property
    def val_slice(self) -> slice | None:
        if self.val_start is None or self.val_end is None:
            return None
        return slice(self.val_start, self.val_end)

    @property
    def test_slice(self) -> slice:
        return slice(self.test_start, self.test_end)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def assert_no_overlap(self) -> None:
        if self.train_end > self.test_start:
            raise ValueError("Train window overlaps test window")
        if self.val_start is not None and self.val_end is not None:
            if self.val_start < self.train_end:
                raise ValueError("Validation overlaps train")
            if self.val_end > self.test_start:
                raise ValueError("Validation overlaps test")
        if self.test_end <= self.test_start:
            raise ValueError("Empty test window")
        if self.train_end <= self.train_start:
            raise ValueError("Empty train window")


def _label(dates: Sequence | None, index: int) -> str:
    if dates is None:
        return str(index)
    return str(pd.Timestamp(dates[index]).date())


def generate_index_folds(
    n_obs: int,
    *,
    train_obs: int,
    val_obs: int = 0,
    test_obs: int = 21,
    step_obs: int = 21,
    min_train_observations: int = 1,
    max_folds: int | None = None,
    dates: Sequence | None = None,
    scheme: str = "sliding",
) -> list[WalkForwardFold]:
    """Build folds from integer offsets (synthetic or generic arrays)."""
    if train_obs < min_train_observations:
        raise ValueError("train_obs is below min_train_observations")
    if test_obs < 1 or step_obs < 1:
        raise ValueError("test_obs and step_obs must be positive")
    folds: list[WalkForwardFold] = []
    origin = 0
    while True:
        if scheme == "expanding":
            train_start = 0
            train_end = origin + train_obs
        else:
            train_start = origin
            train_end = origin + train_obs
        val_start = train_end if val_obs else None
        val_end = train_end + val_obs if val_obs else None
        test_start = val_end if val_end is not None else train_end
        test_end = test_start + test_obs
        if test_end > n_obs:
            break
        if train_end - train_start < min_train_observations:
            origin += step_obs
            continue
        fold = WalkForwardFold(
            fold_id=len(folds) + 1,
            train_start=train_start,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
            train_start_label=_label(dates, train_start),
            train_end_label=_label(dates, train_end - 1),
            val_start_label=_label(dates, val_start) if val_start is not None else None,
            val_end_label=_label(dates, val_end - 1) if val_end else None,
            test_start_label=_label(dates, test_start),
            test_end_label=_label(dates, test_end - 1),
            scheme=scheme,
        )
        fold.assert_no_overlap()
        folds.append(fold)
        if max_folds is not None and len(folds) >= max_folds:
            break
        origin += step_obs
    return folds


def folds_from_config(
    config: dict,
    n_obs: int,
    dates: pd.DatetimeIndex | None = None,
) -> list[WalkForwardFold]:
    """Build folds from the ``walk_forward`` YAML section."""
    wf = config.get("walk_forward") or {}
    scheme = str(wf.get("scheme", "sliding"))
    max_folds = wf.get("max_folds")
    max_folds = int(max_folds) if max_folds is not None else None
    min_train = int(wf.get("min_train_observations", 1))
    use_calendar = bool(wf.get("calendar", False)) and dates is not None
    if use_calendar:
        return generate_calendar_folds(
            dates,
            train_years=int(wf.get("train_years", 5)),
            validation_years=int(wf.get("validation_years", 0)),
            test_years=int(wf.get("test_years", 1)),
            step_years=int(wf.get("step_years", 1)),
            min_train_observations=min_train,
            max_folds=max_folds,
            scheme=scheme,
        )
    train_obs = int(wf.get("train_obs", wf.get("train_window", 80)))
    val_obs = int(wf.get("val_obs", wf.get("val_window", 0)))
    test_obs = int(wf.get("test_obs", wf.get("test_window", 21)))
    step_obs = int(wf.get("step_obs", wf.get("step_size", test_obs)))
    return generate_index_folds(
        n_obs,
        train_obs=train_obs,
        val_obs=val_obs,
        test_obs=test_obs,
        step_obs=step_obs,
        min_train_observations=min_train,
        max_folds=max_folds,
        dates=dates,
        scheme=scheme,
    )


def generate_calendar_folds(
    dates: pd.DatetimeIndex,
    *,
    train_years: int,
    validation_years: int = 0,
    test_years: int = 1,
    step_years: int = 1,
    min_train_observations: int = 252,
    max_folds: int | None = None,
    scheme: str = "sliding",
) -> list[WalkForwardFold]:
    """Build calendar-year folds from a DatetimeIndex."""
    dates = pd.DatetimeIndex(dates)
    years = sorted(set(int(y) for y in dates.year))
    if not years:
        return []
    first_year, last_year = years[0], years[-1]
    folds: list[WalkForwardFold] = []
    train_start_year = first_year
    while True:
        if scheme == "expanding":
            y0 = first_year
            y1 = train_start_year + train_years - 1
        else:
            y0 = train_start_year
            y1 = train_start_year + train_years - 1
        val_y0 = y1 + 1 if validation_years else None
        val_y1 = y1 + validation_years if validation_years else None
        test_y0 = (val_y1 if val_y1 is not None else y1) + 1
        test_y1 = test_y0 + test_years - 1
        if test_y1 > last_year:
            break

        def _span(a: int, b: int) -> tuple[int, int] | None:
            mask = (dates.year >= a) & (dates.year <= b)
            idx = np.flatnonzero(np.asarray(mask))
            if len(idx) == 0:
                return None
            return int(idx[0]), int(idx[-1]) + 1

        tr = _span(y0, y1)
        te = _span(test_y0, test_y1)
        va = _span(val_y0, val_y1) if val_y0 is not None else None
        if tr is None or te is None:
            train_start_year += step_years
            continue
        if tr[1] - tr[0] < min_train_observations:
            train_start_year += step_years
            continue
        fold = WalkForwardFold(
            fold_id=len(folds) + 1,
            train_start=tr[0],
            train_end=tr[1],
            val_start=va[0] if va else None,
            val_end=va[1] if va else None,
            test_start=te[0],
            test_end=te[1],
            train_start_label=str(dates[tr[0]].date()),
            train_end_label=str(dates[tr[1] - 1].date()),
            val_start_label=str(dates[va[0]].date()) if va else None,
            val_end_label=str(dates[va[1] - 1].date()) if va else None,
            test_start_label=str(dates[te[0]].date()),
            test_end_label=str(dates[te[1] - 1].date()),
            scheme=scheme,
        )
        fold.assert_no_overlap()
        folds.append(fold)
        if max_folds is not None and len(folds) >= max_folds:
            break
        train_start_year += step_years
    return folds
