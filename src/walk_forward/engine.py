"""Reusable walk-forward evaluator."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.backtest import backtest_config_from_app_config
from src.walk_forward.baselines import (
    run_buy_and_hold_test,
    run_equal_weight_test,
    run_markowitz_fold,
)
from src.walk_forward.config import (
    apply_variant,
    estimate_workload,
    print_workload,
    resolve_mode_config,
    walk_forward_section,
)
from src.walk_forward.folds import WalkForwardFold, folds_from_config
from src.walk_forward.plots import save_standard_plots
from src.walk_forward.reporting import (
    fold_boundary_indices,
    fold_row,
    metrics_json_path,
    result_metrics_row,
    save_tables,
    seed_aggregate,
    seed_row_from_stitched,
    stitch_per_seed,
    stitch_results,
    write_json,
)
from src.walk_forward.rl import (
    evaluate_rl_on_test,
    fit_fold_hmm,
    train_pool_for_fold,
    train_rl_on_fold,
)


RL_ALGORITHMS = ("ppo", "sac", "dqn")
BASELINE_ALGORITHMS = ("equal_weight", "buy_and_hold", "markowitz")


def _strategy_name(algorithm: str, variant: str | None) -> str:
    if algorithm in BASELINE_ALGORITHMS or not variant or variant == "base":
        if algorithm in BASELINE_ALGORITHMS:
            return algorithm
        return f"{algorithm}_base"
    return f"{algorithm}_{variant}"


def _fold_dir(output_dir: Path, fold: WalkForwardFold) -> Path:
    return output_dir / f"fold_{fold.fold_id:03d}"


def run_walk_forward(
    returns: np.ndarray,
    config: dict[str, Any],
    *,
    output_dir: Path,
    dates=None,
    tickers: list[str] | None = None,
    asset_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Run the full walk-forward pipeline. Metrics use concatenated test periods only."""
    cfg = deepcopy(config)
    wf = walk_forward_section(cfg)
    folds = folds_from_config(cfg, len(returns), dates=dates)
    if not folds:
        raise ValueError("No walk-forward folds could be generated from the data/config")

    algorithms = list(wf.get("algorithms") or ["equal_weight"])
    variants = list(wf.get("variants") or ["base"])
    seeds = [int(s) for s in (wf.get("seeds") or [cfg.get("seed", 42)])]
    fit_hmm = bool(wf.get("fit_hmm", False)) or any(v == "risk_regime" for v in variants)
    refit_frequency = max(int(wf.get("refit_frequency", 1)), 1)

    # Shared economic costs: evaluate on the base (non-risk-overlay) config.
    eval_cfg = apply_variant(cfg, "base")
    bt_config = backtest_config_from_app_config(eval_cfg)

    workload = estimate_workload(cfg, len(folds))
    print_workload(workload)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "experiment_summary.json", {
        "workload": workload,
        "folds": [f.to_dict() for f in folds],
        "n_folds": len(folds),
        "n_seeds": len(seeds),
        "n_observations": int(len(returns)),
        "n_assets": int(returns.shape[1]),
        "tickers": tickers,
        "aggregation": (
            "Baselines: one chronological stitched OOS path. "
            "RL: one stitched OOS path per seed, then mean/std across seeds. "
            "Seeds are never concatenated into one wealth series."
        ),
        "claim": (
            "Do not claim 100K trajectories unless n_generated_trajectories is 100000+. "
            "OOS metrics use concatenated test windows only. "
            "Do not report a multi-seed RL metric as a single portfolio trajectory."
        ),
    })

    fold_rows: list[dict[str, Any]] = []
    per_strategy: dict[str, list] = {}
    per_strategy_seed: dict[tuple[str, int], list] = {}
    fold_lengths: list[int] = []
    oos_regime_states: list[np.ndarray] = []
    model_cache: dict[tuple, dict[str, Any]] = {}
    traj_records: list[dict[str, Any]] = []

    for fold in folds:
        fdir = _fold_dir(output_dir, fold)
        fdir.mkdir(parents=True, exist_ok=True)
        fold_meta = {
            "fold": fold.to_dict(),
            "seed_list": seeds,
            "algorithms": algorithms,
            "variants": variants,
            "risk_settings": cfg.get("risk"),
            "regime_settings": cfg.get("regime"),
            "environment": cfg.get("environment"),
            "ppo": {k: cfg.get("ppo", {}).get(k) for k in ("total_timesteps", "learning_rate", "n_steps")},
            "sac": {k: cfg.get("sac", {}).get(k) for k in ("total_timesteps", "learning_rate")},
            "dqn": {k: cfg.get("dqn", {}).get(k) for k in ("total_timesteps", "learning_rate")},
            "note": "Train/val/test are chronological. Test data is never used for fitting.",
        }
        write_json(fdir / "metadata.json", fold_meta)
        fold_lengths.append(fold.test_end - fold.test_start)
        print(
            f"Fold {fold.fold_id}: train {fold.train_start_label} - {fold.train_end_label} | "
            f"val {fold.val_start_label} - {fold.val_end_label} | "
            f"test {fold.test_start_label} - {fold.test_end_label}"
        )

        hmm_meta = None
        if fit_hmm:
            _, _, hmm_meta, test_states = fit_fold_hmm(returns, fold, cfg, tickers=tickers)
            write_json(fdir / "hmm_stats.json", hmm_meta)
            oos_regime_states.append(np.asarray(test_states, dtype=int))

        for algo in algorithms:
            if algo == "equal_weight":
                result = run_equal_weight_test(returns[fold.test_slice], bt_config)
                _store(fold, "equal_weight", None, None, result, fold_rows, per_strategy, per_strategy_seed, fdir)
            elif algo == "buy_and_hold":
                result = run_buy_and_hold_test(returns[fold.test_slice], bt_config)
                _store(fold, "buy_and_hold", None, None, result, fold_rows, per_strategy, per_strategy_seed, fdir)
            elif algo == "markowitz":
                result, mk_meta = run_markowitz_fold(returns, fold, cfg, bt_config)
                write_json(fdir / "markowitz_fit.json", mk_meta)
                _store(fold, "markowitz", None, None, result, fold_rows, per_strategy, per_strategy_seed, fdir)
            elif algo in RL_ALGORITHMS:
                for variant in variants:
                    vcfg = apply_variant(cfg, variant)
                    for seed in seeds:
                        name = _strategy_name(algo, variant)
                        cache_key = (algo, variant, seed)
                        should_refit = ((fold.fold_id - 1) % refit_frequency == 0) or (
                            cache_key not in model_cache
                        )
                        run_dir = fdir / name / f"seed_{seed}"
                        if should_refit:
                            pool, pool_info = train_pool_for_fold(returns, fold, vcfg, tickers=tickers)
                            pool_info["algorithm"] = algo
                            pool_info["variant"] = variant
                            pool_info["seed"] = seed
                            pool_info["total_timesteps"] = int(
                                vcfg.get(algo, {}).get("total_timesteps", 0)
                            )
                            traj_records.append(pool_info)
                            write_json(run_dir / "trajectory_usage.json", pool_info)
                            train_result = train_rl_on_fold(
                                algo, pool, vcfg, seed=seed, output_dir=run_dir
                            )
                            model_cache[cache_key] = train_result
                        else:
                            train_result = model_cache[cache_key]
                            write_json(
                                run_dir / "reused_checkpoint.json",
                                {
                                    "refit_frequency": refit_frequency,
                                    "reused": True,
                                    "checkpoint_path": train_result.get("checkpoint_path"),
                                },
                            )
                        result = evaluate_rl_on_test(
                            algo,
                            train_result,
                            returns,
                            fold,
                            vcfg,
                            bt_config,
                            strategy_name=name,
                            tickers=tickers,
                        )
                        _store(
                            fold, name, variant, seed, result,
                            fold_rows, per_strategy, per_strategy_seed, fdir,
                        )
            else:
                raise ValueError(f"Unknown algorithm {algo!r}")

        write_json(fdir / "fold_complete.json", {"fold_id": fold.fold_id, "hmm": hmm_meta is not None})

    initial = float(bt_config.initial_portfolio_value)
    n_folds = len(folds)
    test_period = ""
    if folds:
        test_period = f"{folds[0].test_start_label} to {folds[-1].test_end_label}"

    baseline_stitched: dict[str, Any] = {}
    stitched_rows: list[dict[str, Any]] = []
    for name, parts in per_strategy.items():
        baseline_stitched[name] = stitch_results(
            parts,
            strategy_name=name,
            initial_value=initial,
            risk_free_rate=bt_config.risk_free_rate,
            trading_days_per_year=bt_config.trading_days_per_year,
            confidence_level=bt_config.confidence_level,
        )
        row = result_metrics_row(baseline_stitched[name])
        row["strategy"] = name
        row["seed"] = ""
        row["n_folds"] = n_folds
        row["n_seeds"] = 0
        row["aggregation"] = "stitched_oos_test"
        row["test_period"] = test_period
        row["note"] = "Deterministic baseline; one chronological OOS path."
        stitched_rows.append(row)

    seed_stitched = stitch_per_seed(
        per_strategy_seed,
        initial_value=initial,
        risk_free_rate=bt_config.risk_free_rate,
        trading_days_per_year=bt_config.trading_days_per_year,
        confidence_level=bt_config.confidence_level,
    )
    seed_rows: list[dict[str, Any]] = []
    timesteps_by_algo = {
        "ppo": int(cfg.get("ppo", {}).get("total_timesteps", 0)),
        "sac": int(cfg.get("sac", {}).get("total_timesteps", 0)),
        "dqn": int(cfg.get("dqn", {}).get("total_timesteps", 0)),
    }
    for (name, seed), st in seed_stitched.items():
        algo = name.split("_")[0]
        seed_rows.append(
            seed_row_from_stitched(
                st,
                strategy=name,
                seed=seed,
                n_folds=n_folds,
                test_period=test_period,
                training_timesteps=timesteps_by_algo.get(algo),
            )
        )

    paths = save_tables(
        output_dir,
        fold_rows,
        n_folds=n_folds,
        baseline_stitched_rows=stitched_rows,
        seed_rows=seed_rows,
        test_period=test_period,
        training_timesteps=timesteps_by_algo,
    )
    boundaries = fold_boundary_indices(fold_lengths)
    regime_cat = np.concatenate(oos_regime_states) if oos_regime_states else None
    headline_comparison: list[tuple[str, float, float]] = []
    for row in stitched_rows:
        headline_comparison.append(
            (str(row["strategy"]), float(row["sharpe"]), float(row["cagr"]))
        )
    if seed_rows:
        agg = seed_aggregate(pd.DataFrame(seed_rows))
        for _, arow in agg.iterrows():
            label = f"{arow['strategy']} (mean of {int(arow['n_seeds'])} seeds)"
            headline_comparison.append(
                (label, float(arow["sharpe_mean"]), float(arow["cagr_mean"]))
            )
    plot_manifest = save_standard_plots(
        output_dir / "plots",
        baseline_stitched,
        seed_stitched=seed_stitched,
        boundaries=boundaries,
        asset_labels=asset_labels or tickers,
        regime_states=regime_cat,
        risk_free_rate=bt_config.risk_free_rate,
        configured_seeds=seeds,
        headline_comparison=headline_comparison,
    )
    write_json(output_dir / "plots" / "plot_series_manifest.json", plot_manifest)
    write_json(output_dir / "headline_summary.json", {
        "n_folds": n_folds,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "test_period": test_period,
        "training_timesteps": timesteps_by_algo,
        "algorithms": algorithms,
        "variants": variants,
        "aggregation": (
            "RL headline metrics are mean ± std across seeds of per-seed "
            "stitched OOS test metrics. They are not from one continuous "
            "multi-seed portfolio trajectory."
        ),
        "plot_series": plot_manifest.get("wealth_drawdown_series"),
        "representative_plot_series": plot_manifest.get("representative_series"),
    })
    write_json(output_dir / "trajectory_usage.json", {
        "records": traj_records,
        "note": "n_generated_trajectories is extra GBM only; historical train window is always used.",
    })
    return {
        "folds": folds,
        "fold_rows": fold_rows,
        "stitched": baseline_stitched,
        "seed_stitched": seed_stitched,
        "stitched_rows": stitched_rows,
        "seed_rows": seed_rows,
        "paths": {k: str(v) for k, v in paths.items()},
        "output_dir": str(output_dir),
        "workload": workload,
        "fold_lengths": fold_lengths,
        "boundaries": boundaries,
        "n_folds": n_folds,
        "n_seeds": len(seeds),
    }


def _store(
    fold: WalkForwardFold,
    name: str,
    variant: str | None,
    seed: int | None,
    result,
    fold_rows: list,
    per_strategy: dict,
    per_strategy_seed: dict,
    fdir: Path,
) -> None:
    fold_rows.append(fold_row(fold, name, result, seed=seed, variant=variant))
    if seed is None:
        per_strategy.setdefault(name, []).append(result)
    else:
        per_strategy_seed.setdefault((name, int(seed)), []).append(result)
    write_json(metrics_json_path(fdir, name, seed), result_metrics_row(result))


def prepare_config(config: dict[str, Any], mode: str) -> dict[str, Any]:
    return resolve_mode_config(config, mode)
