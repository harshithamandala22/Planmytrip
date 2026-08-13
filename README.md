# Stock Price Forecasting: ML, Time Series, and Deep Learning

A college / internship portfolio project that compares **Linear Regression, ARIMA, and LSTM** for **next-day stock closing-price** forecasting. It emphasizes chronological validation, causal feature engineering, consistent holdout metrics, and clear reporting.

> **Note on scope:** Random Forest and XGBoost were evaluated during development and deliberately removed. On this task (single-ticker, next-day close, ~2,000 rows) they did not beat the persistence baseline, and walk-forward testing showed their errors got *worse* — not better — as more historical price range was added, because tree ensembles cannot extrapolate beyond the price range they were trained on. Rather than keep underperforming models around for the sake of a longer model list, they were cut. See [Key Findings](#key-findings) for the evidence.

> **Disclaimer:** This is an educational project, not financial advice. Stock prices are noisy; a strong test score does not guarantee future returns.

## Problem Statement

Given a history of daily OHLCV prices, forecast the **next trading day's closing price**. The project asks which modeling approach works best on a held-out recent period, and whether any model reliably beats a simple persistence baseline (tomorrow's close ≈ today's close).

## Dataset

- **Source:** Yahoo Finance via `yfinance` (`auto_adjust=True`)
- **Default ticker:** `HONAUT.NS` (Honeywell Automation India)
- **Default history:** `2018-01-01` → latest available
- **Fields used:** Open, High, Low, Close, Volume
- **Split:** chronological **80% train / 20% test** (no random shuffling)

Raw CSVs are saved under `data/` for reproducibility.

## Feature Engineering

All indicators are **backward-looking** (no look-ahead bias). Same-day OHLCV is allowed because the task is an **end-of-day → next-day** forecast.

| Group | Features |
|-------|----------|
| Price / volume | Open, High, Low, Close, Volume |
| Returns / risk | Return_1d, Volatility_10 |
| Trend | SMA_10, SMA_20, EMA_10 |
| Momentum | RSI_14, MACD, MACD_Signal |
| Bands / range | BB_Upper, BB_Lower, ATR_14 |
| Lags | Close_Lag_1/2/3/5/7/14 |
| Rolling stats | Rolling_Mean/Std for 5, 10, 20 |

**Target:** `Target[t] = Close[t + 1]` (next day's close).

Rows with incomplete warm-up history are dropped. Feature lists exclude the target and any non-OHLCV extras from the download.

## Models Compared

| Model | Role |
|-------|------|
| Persistence Baseline | Tomorrow = today (finance sanity check) |
| Linear Regression | Interpretable linear baseline on engineered features |
| ARIMA | Classical univariate series model; **order chosen by AIC** over `p=0–5`, `d=0–2`, `q=0–5`; evaluated with **rolling one-step** next-day forecasts |
| LSTM | Sequence model on scaled closes; **EarlyStopping** with `restore_best_weights=True` |

Every model is evaluated on the **same next-day close target** and the same test dates.

## Evaluation Metrics

Holdout (test-set) metrics only — one consistent comparison table for every model:

| Metric | Meaning |
|--------|---------|
| **MAE** | Average absolute error |
| **RMSE** | Penalizes large misses (primary ranking metric) |
| **MAPE (%)** | Scale-friendly percentage error |
| **R²** | Variance explained on the test set |
| **Directional Accuracy (%)** | Share of days where `sign(Prediction − Close)` matches `sign(Target − Close)` |

Training metrics were intentionally **not** mixed into the comparison table: they are inconsistently defined across ARIMA/LSTM and encourage overfitting narratives that do not reflect generalization.

## Results

Reproduce with `python train.py --ticker HONAUT.NS --start 2018-01-01`. Latest holdout comparison:

| Model | MAE | RMSE | MAPE (%) | R² | Directional Accuracy (%) |
|-------|-----|------|----------|----|--------------------------|
| Persistence Baseline | 433.1 | 617.9 | 1.23 | 0.969 | 1.19* |
| ARIMA(0,1,0) | 433.1 | 617.9 | 1.23 | 0.969 | 1.19* |
| Linear Regression | 439.4 | 624.2 | 1.25 | 0.969 | 49.4 |
| LSTM | 865.5 | 1102.4 | 2.53 | 0.902 | 48.0 |

\*A pure random-walk forecast (`ŷ = C_t`) gives `sign(Prediction − Close) = 0`, so directional accuracy only counts flat days under the project definition; whenever AIC selects a non-trivial order (`p`/`q` > 0), ARIMA's directional accuracy becomes meaningful again (see the walk-forward table below, where folds selecting `(2,1,3)`/`(3,1,2)` score ~47–51%).

**Reproducibility note:** `HONAUT.NS` trades live on the NSE. If you run `train.py` while the market is open, `yfinance` returns a continuously-updating (not-yet-finalized) last daily bar, so re-running minutes apart can shift the last row slightly and, occasionally, which ARIMA order AIC selects (a genuine ARIMA-with-MLE property, not a bug — pure `(0,1,0)` random-walk orders were selected in earlier runs on slightly earlier data pulls). For a fully reproducible number to quote, pass `--end` with a fixed past date, or rerun after market close.

Artifacts:

- `reports/model_metrics.csv` — full comparison table
- `reports/prediction_comparison.png` — actual vs predicted paths
- `reports/rmse_comparison.png` — RMSE bar chart

## Key Findings

- Chronological validation is mandatory; random splits leak future information.
- On this ticker, **AIC selects ARIMA(0,1,0)** (random walk), which matches persistence — a strong interview talking point about efficient-ish short-horizon prices.
- Engineered features do not beat persistence on next-day *levels*; Linear Regression is closest among ML models.
- Directional accuracy for ML models sits near ~47–50% (coin-flip territory), showing level RMSE can look strong while up/down calls remain weak.
- Multi-step ARIMA without updating was previously incomparable; rolling one-step forecasts fix that.
- LSTM needs train-only scaling, explicit next-day sequences, and early stopping to avoid leakage and misaligned scores.
- **Tree ensembles (Random Forest, XGBoost) were tested and removed.** They never beat the persistence baseline on this ticker, and walk-forward validation showed *why*: on a fold where the stock rallied past its training-period high, their RMSE spiked ~5x while Linear Regression, ARIMA, and Persistence (which reference the current price directly) stayed stable — tree splits cannot extrapolate beyond the price range they were trained on. A follow-up experiment using ~24 years of history (2002–2026) instead of ~8 (2018–2026) made this *worse*, not better: RF/XGBoost RMSE roughly tripled, because more history widened the gap between the trees' learned price range and today's price. More data does not fix an extrapolation problem, so they were cut rather than kept as decoration. LSTM was kept despite also losing, since more data *did* shrink its gap to the baseline (RMSE improved ~23% with the longer history) — a fundamentally different and more data-dependent failure mode worth showing.
- **A single 80/20 split can still hide instability even after removing the trees.** Walk-forward validation (below) confirms Persistence, ARIMA, and Linear Regression stay closely ranked across all 5 expanding-window folds — a legitimate stability check, even though it no longer surfaces a dramatic failure.

## Walk-Forward (Expanding-Window) Validation

`train.py` uses one chronological 80/20 split, which only tests models on one slice of history. `walk_forward.py` repeats the comparison across several **expanding-window folds**: each fold trains on everything up to a point and tests on the next unseen block, then the training window grows to absorb that block before the next fold. This is the standard way to check whether a result is robust or just a lucky split. It is a separate, read-only evaluation script — it does not change the production model used by `app.py`.

```bash
python walk_forward.py --ticker HONAUT.NS --start 2018-01-01 --n-splits 5
```

Options:

- `--n-splits` (default `5`) — number of expanding-window folds
- `--min-train-fraction` (default `0.5`) — size of the initial training window before fold 0
- `--include-lstm` — also retrain a fresh LSTM per fold (off by default; multiplies runtime by `n-splits`, so it is opt-in)

On `HONAUT.NS` with 5 folds (no LSTM), a full run takes **~16 minutes** on a laptop CPU, dominated by the per-fold ARIMA AIC grid search. Mean ± std across folds:

| Model | RMSE (mean ± std) | Directional Accuracy (%) (mean ± std) |
|-------|--------------------|-----------------------------------------|
| Persistence Baseline | 661 ± 175 | 0.5 ± 0.8 |
| ARIMA | 663 ± 172 | 30.2 ± 26.5 |
| Linear Regression | 681 ± 188 | 50.0 ± 2.9 |

All three remaining models stay closely ranked across every fold — no single split is propping up an unstable result. ARIMA's selected order varied across folds (`(3,1,2)`, `(2,1,3)`, `(2,1,3)`, `(0,1,0)`, `(0,1,0)`) as more history became available, which is itself a useful observation about how much a "best order" can depend on the sample window.

**Why this table used to include Random Forest and XGBoost, and why it doesn't now:** earlier versions of this project kept them in the comparison. On fold 2, both spiked to RMSE ≈ 4,850 (≈5x every other model) because the price rallied past its training-period high and tree splits can't extrapolate past the range they were fit on. That result was real and reproducible, but it also demonstrated that tree ensembles are the wrong tool for this problem rather than a viable candidate worth tuning further — so they were removed from the project instead of left in as a permanently-losing entry.

Outputs:

- `reports/walk_forward_folds.csv` — every model's metrics per fold
- `reports/walk_forward_summary.csv` — mean ± std per model across folds
- `reports/walk_forward_rmse.png` — RMSE per fold, one line per model

## Limitations

- Uses public Yahoo Finance data (possible delays / gaps).
- No news, fundamentals, order-book, or macro features.
- Single chronological split (not walk-forward CV).
- Point forecasts only (no prediction intervals / trading costs).
- Dashboard forecast uses the Linear Regression model; ARIMA/LSTM remain comparison-only.
- No tabular tree ensembles (Random Forest, XGBoost); tested and removed for this task — see [Key Findings](#key-findings).

## Future Work

- Probabilistic forecasts and calibration plots
- Regime-aware models or hybrid ARIMA + residual ML
- Transaction-cost–aware directional strategies
- Hyperparameter tuning with time-series-safe search
- Licensed market-data feed for a production dashboard

## Folder structure

```text
stock-price-forecasting/
├── app.py                    # optional Streamlit dashboard
├── train.py                  # complete end-to-end experiment (single split)
├── walk_forward.py           # expanding-window cross-validation report
├── predict.py                # CLI next-day forecast
├── requirements.txt
├── notebooks/
│   └── stock_forecasting_walkthrough.ipynb
├── src/
│   ├── config.py             # paths and experiment defaults
│   ├── data.py               # download and save data
│   ├── eda.py                # exploratory plots
│   ├── features.py           # technical indicators and lags
│   ├── models.py             # model factories, ARIMA order search, LSTM helpers
│   ├── validation.py         # expanding-window split generator
│   ├── evaluate.py           # metrics and charts
│   └── predict.py            # load production model + forecast
├── data/                     # generated raw CSV files
├── models/                   # generated trained models
└── reports/                  # charts and metrics
```

## Setup

```bash
pip install -r requirements.txt
```

TensorFlow can be slow to install. You can still run all non-deep-learning models with `--skip-lstm`.

## Run the full experiment

```bash
python train.py --ticker HONAUT.NS --start 2018-01-01
```

Useful alternatives:

```bash
python train.py --ticker RELIANCE.NS --start 2018-01-01
python train.py --ticker MSFT --start 2019-01-01 --skip-lstm
```

Outputs include EDA plots, the metrics CSV, prediction/RMSE charts, and trained artifacts under `models/`.

For a more rigorous check across multiple time periods, also run the [walk-forward validation](#walk-forward-expanding-window-validation):

```bash
python walk_forward.py --ticker HONAUT.NS --start 2018-01-01 --n-splits 5
```

## Run the optional dashboard

```bash
python train.py --ticker HONAUT.NS --start 2018-01-01
streamlit run app.py
```

The dashboard refreshes Honeywell Automation India (`HONAUT.NS`) intraday display every 60 seconds and shows a next-trading-day forecast from the saved Linear Regression model. It does **not** retrain on every refresh.

```bash
python predict.py --ticker HONAUT.NS
```

## How to explain this in an interview

- **Why a chronological split?** Future observations must not influence training.
- **Why remove Train_* columns from the leaderboard?** Fair comparison uses the same holdout metrics for every model family.
- **Why AIC for ARIMA?** Avoids arbitrary hardcoded orders; selects a parsimonious fit on training data only.
- **Why directional accuracy?** Price-level RMSE can look strong while getting up/down calls wrong.
- **How did you prevent leakage?** Causal indicators, train-only scaling, next-day targets, and no test labels inside LSTM/ARIMA fitting.
- **Why walk-forward validation on top of a single split?** One split can hide instability. It's still run here even though the current model set (Persistence/ARIMA/Linear Regression/LSTM) stays stable across folds — the same script previously caught Random Forest/XGBoost failing 5x on one fold, which is why they were removed.
- **Why were Random Forest and XGBoost removed instead of kept as "extra" models?** They never beat the persistence baseline here, and a controlled experiment with ~3x more history made their error worse, not better — proof the failure was a structural extrapolation limit, not a fixable data-size issue. Keeping a model in a comparison table that you already know is the wrong tool for the job isn't rigor, it's padding.

## Resume bullet

Built a Python stock-price forecasting pipeline using Yahoo Finance data and causal technical features; compared Linear Regression, AIC-selected ARIMA, and early-stopped LSTM against a persistence baseline on next-day close with chronological and walk-forward validation and directional accuracy; evaluated and rejected tree ensembles (Random Forest, XGBoost) after diagnosing a genuine extrapolation failure under walk-forward testing.
