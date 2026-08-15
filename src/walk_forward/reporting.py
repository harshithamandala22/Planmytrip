"""Fold-level and aggregate walk-forward reporting.

Seeds are never concatenated into one wealth/return path. RL headline
metrics are mean ± std of per-seed stitched OOS metrics. Baselines have
one stitched OOS series (no training seed).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.backtest import BacktestResult
from src.evaluation.metrics import compute_all_metrics


SEED_METRIC_COLUMNS = [
    "cagr",
    "volatility",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "cvar",
    "avg_turnover",
    "total_turnover",
    "total_transaction_costs",
    "total_slippage",
    "final_value",
]


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=json_default)


def metrics_json_path(fold_dir: Path, strategy: str, seed: int | None) -> Path:
    """Unambiguous metrics path: fold + strategy + seed (when seeded)."""
    if seed is None:
        return fold_dir / f"{strategy}_metrics.json"
    return fold_dir / strategy / f"seed_{seed}" / "metrics.json"


def result_metrics_row(result: BacktestResult) -> dict[str, float]:
    if result.metrics and "cagr" in result.metrics:
        row = dict(result.metrics)
    else:
        row = compute_all_metrics(
            result.returns,
            result.turnovers,
            transaction_costs=result.transaction_costs,
            final_value=float(result.values[-1]) if len(result.values) else None,
        )
    row["total_slippage"] = float(np.sum(result.slippage_costs)) if len(result.slippage_costs) else 0.0
    row["total_transaction_costs"] = float(np.sum(result.transaction_costs))
    row["final_value"] = float(result.values[-1])
    if "total_turnover" not in row:
        row["total_turnover"] = float(np.sum(result.turnovers)) if len(result.turnovers) else 0.0
    return row


def stitch_results(
    results: list[BacktestResult],
    *,
    strategy_name: str,
    initial_value: float,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
    confidence_level: float = 0.95,
) -> BacktestResult:
    """Concatenate out-of-sample test returns across folds of ONE series.

    Callers must pass folds of a single strategy and, for RL, a single seed.
    Never pass mixed-seed results.
    """
    if not results:
        raise ValueError("No results to stitch")
    returns = np.concatenate([r.returns for r in results])
    turnovers = np.concatenate([r.turnovers for r in results])
    txn = np.concatenate([r.transaction_costs for r in results])
    slip = np.concatenate([r.slippage_costs for r in results])
    wealth = initial_value * np.cumprod(1.0 + returns)
    values = np.concatenate([[initial_value], wealth])
    weights: list[np.ndarray] = [results[0].weights[0].copy()]
    for r in results:
        weights.extend(r.weights[1:])
    metrics = compute_all_metrics(
        returns,
        turnovers,
        risk_free_rate=risk_free_rate,
        trading_days_per_year=trading_days_per_year,
        confidence_level=confidence_level,
        transaction_costs=txn,
        final_value=float(values[-1]),
    )
    metrics["total_slippage"] = float(np.sum(slip))
    return BacktestResult(
        strategy_name=strategy_name,
        returns=returns,
        values=values,
        weights=weights,
        turnovers=turnovers,
        transaction_costs=txn,
        slippage_costs=slip,
        metrics=metrics,
    )


def stitch_per_seed(
    per_strategy_seed: dict[tuple[str, int], list[BacktestResult]],
    *,
    initial_value: float,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
    confidence_level: float = 0.95,
) -> dict[tuple[str, int], BacktestResult]:
    """One chronological OOS path per (strategy, seed). Seeds stay separate."""
    out: dict[tuple[str, int], BacktestResult] = {}
    for (name, seed), parts in per_strategy_seed.items():
        if not parts:
            continue
        label = f"{name} seed {seed}"
        out[(name, int(seed))] = stitch_results(
            parts,
            strategy_name=label,
            initial_value=initial_value,
            risk_free_rate=risk_free_rate,
            trading_days_per_year=trading_days_per_year,
            confidence_level=confidence_level,
        )
    return out


def fold_boundary_indices(fold_lengths: list[int]) -> list[int]:
    """Return x positions (after each fold except the last) for plot markers."""
    bounds = []
    acc = 0
    for length in fold_lengths[:-1]:
        acc += length
        bounds.append(acc)
    return bounds


def fold_row(
    fold,
    strategy: str,
    result: BacktestResult,
    *,
    seed: int | None = None,
    variant: str | None = None,
) -> dict[str, Any]:
    metrics = result_metrics_row(result)
    return {
        "fold_id": fold.fold_id,
        "fold": fold.fold_id,
        "strategy": strategy,
        "variant": variant or "",
        "seed": "" if seed is None else int(seed),
        "train_start": fold.train_start_label,
        "train_end": fold.train_end_label,
        "validation_start": fold.val_start_label or "",
        "validation_end": fold.val_end_label or "",
        "test_start": fold.test_start_label,
        "test_end": fold.test_end_label,
        "train_period": f"{fold.train_start_label} - {fold.train_end_label}",
        "validation_period": (
            f"{fold.val_start_label} - {fold.val_end_label}"
            if fold.val_start_label
            else ""
        ),
        "test_period": f"{fold.test_start_label} - {fold.test_end_label}",
        "cagr": metrics["cagr"],
        "volatility": metrics["volatility"],
        "sharpe": metrics["sharpe"],
        "sortino": metrics["sortino"],
        "max_drawdown": metrics["max_drawdown"],
        "calmar": metrics.get("calmar", 0.0),
        "cvar": metrics.get("cvar", 0.0),
        "avg_turnover": metrics.get("avg_turnover", 0.0),
        "total_turnover": metrics.get("total_turnover", 0.0),
        "total_transaction_costs": metrics["total_transaction_costs"],
        "total_slippage": metrics["total_slippage"],
        "final_value": metrics["final_value"],
        "n_test_days": int(len(result.returns)),
    }


def seed_row_from_stitched(
    result: BacktestResult,
    *,
    strategy: str,
    seed: int,
    n_folds: int,
    variant: str = "",
    test_period: str = "",
    training_timesteps: int | None = None,
) -> dict[str, Any]:
    """One row: metrics of a single seed's stitched OOS test path."""
    metrics = result_metrics_row(result)
    row: dict[str, Any] = {
        "strategy": strategy,
        "variant": variant,
        "seed": int(seed),
        "n_folds": int(n_folds),
        "n_seeds": 1,
        "aggregation": "stitched_oos_test_per_seed",
        "test_period": test_period,
        "training_timesteps": training_timesteps if training_timesteps is not None else "",
        "note": (
            "Metrics are from this seed's concatenated test windows only. "
            "Not pooled with other seeds."
        ),
    }
    for col in SEED_METRIC_COLUMNS:
        row[col] = metrics.get(col, 0.0)
    return row


def seed_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean/std across seeds of already-computed per-seed stitched metrics.

    Does not concatenate seed return series.
    """
    if df.empty or "seed" not in df.columns:
        return pd.DataFrame()
    work = df.copy()
    work = work[work["seed"].astype(str).str.len() > 0]
    if work.empty:
        return pd.DataFrame()
    group_cols = ["strategy"]
    if "variant" in work.columns and work["variant"].astype(str).str.len().gt(0).any():
        group_cols.append("variant")
    rows = []
    for keys, part in work.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec: dict[str, Any] = {col: keys[i] for i, col in enumerate(group_cols)}
        rec["n_seeds"] = int(part["seed"].nunique())
        rec["n_folds"] = int(part["n_folds"].iloc[0]) if "n_folds" in part.columns else ""
        rec["aggregation"] = "mean_std_across_seeds"
        rec["note"] = (
            "mean/std of per-seed stitched OOS metrics. "
            "Seed return paths are not concatenated."
        )
        for col in SEED_METRIC_COLUMNS:
            if col not in part.columns:
                continue
            rec[f"{col}_mean"] = float(part[col].mean())
            rec[f"{col}_std"] = float(part[col].std(ddof=1)) if len(part) > 1 else 0.0
        rows.append(rec)
    return pd.DataFrame(rows)


def fold_dimension_summary(fold_rows: list[dict[str, Any]], strategy: str) -> dict[str, int]:
    """Temporal folds vs training seeds for one strategy (not row counts)."""
    df = pd.DataFrame(fold_rows)
    if df.empty:
        return {"n_folds": 0, "n_seeds": 0}
    part = df[df["strategy"] == strategy]
    if part.empty:
        return {"n_folds": 0, "n_seeds": 0}
    n_folds = int(part["fold_id"].nunique()) if "fold_id" in part.columns else int(part["fold"].nunique())
    seeds = part["seed"].replace("", np.nan).dropna()
    n_seeds = int(seeds.nunique()) if len(seeds) else 0
    return {"n_folds": n_folds, "n_seeds": n_seeds}


def build_headline_rows(
    *,
    n_folds: int,
    baseline_stitched_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    test_period: str,
    training_timesteps: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Strategy-level summary that cannot be mistaken for a mixed-seed path."""
    rows: list[dict[str, Any]] = []
    timesteps = training_timesteps or {}
    for brow in baseline_stitched_rows:
        rec = {
            "strategy": brow["strategy"],
            "n_folds": int(n_folds),
            "n_seeds": 0,
            "aggregation": "stitched_oos_test",
            "test_period": test_period,
            "training_timesteps": "",
            "note": (
                "Deterministic baseline: one chronological OOS path "
                f"across {n_folds} temporal folds. No training seed."
            ),
        }
        for col in SEED_METRIC_COLUMNS:
            rec[f"{col}_mean"] = brow.get(col, 0.0)
            rec[f"{col}_std"] = 0.0
        rows.append(rec)
    seed_df = pd.DataFrame(seed_rows) if seed_rows else pd.DataFrame()
    if not seed_df.empty:
        agg = seed_aggregate(seed_df)
        for _, arow in agg.iterrows():
            rec = dict(arow)
            rec["n_folds"] = int(n_folds)
            rec["test_period"] = test_period
            name = str(rec.get("strategy", ""))
            algo = name.split("_")[0] if name else ""
            rec["training_timesteps"] = timesteps.get(name, timesteps.get(algo, ""))
            rec["note"] = (
                f"RL headline: mean ± std across {int(rec.get('n_seeds', 0))} seeds "
                f"of per-seed stitched OOS metrics over {n_folds} temporal folds. "
                "Not a single continuous portfolio trajectory."
            )
            rows.append(rec)
    return rows


def save_tables(
    output_dir: Path,
    fold_rows: list[dict[str, Any]],
    *,
    n_folds: int,
    baseline_stitched_rows: list[dict[str, Any]] | None = None,
    seed_rows: list[dict[str, Any]] | None = None,
    test_period: str = "",
    training_timesteps: dict[str, int] | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_df = pd.DataFrame(fold_rows)
    paths = {"fold_metrics": output_dir / "fold_metrics.csv"}
    fold_df.to_csv(paths["fold_metrics"], index=False)

    baseline_stitched_rows = baseline_stitched_rows or []
    seed_rows = seed_rows or []
    headline = build_headline_rows(
        n_folds=n_folds,
        baseline_stitched_rows=baseline_stitched_rows,
        seed_rows=seed_rows,
        test_period=test_period,
        training_timesteps=training_timesteps,
    )
    paths["aggregate_results"] = output_dir / "aggregate_results.csv"
    pd.DataFrame(headline).to_csv(paths["aggregate_results"], index=False)

    stitched_out = list(baseline_stitched_rows) + list(seed_rows)
    if stitched_out:
        paths["stitched_metrics"] = output_dir / "stitched_metrics.csv"
        pd.DataFrame(stitched_out).to_csv(paths["stitched_metrics"], index=False)
    if seed_rows:
        seed_df = pd.DataFrame(seed_rows)
        paths["seed_metrics"] = output_dir / "seed_metrics.csv"
        seed_df.to_csv(paths["seed_metrics"], index=False)
        paths["seed_aggregate"] = output_dir / "seed_aggregate.csv"
        seed_aggregate(seed_df).to_csv(paths["seed_aggregate"], index=False)
    return paths
