# Retail Demand Forecasting: Corporación Favorita

[![Tests](https://github.com/Ishmam0Ahmed/retail-demand-forecasting-favorita/actions/workflows/tests.yml/badge.svg)](https://github.com/Ishmam0Ahmed/retail-demand-forecasting-favorita/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-open-00876b)](https://ishmam0ahmed.github.io/retail-demand-forecasting-favorita/)
![Python](https://img.shields.io/badge/python-3.11%2B-1c2721)
![LightGBM](https://img.shields.io/badge/model-LightGBM-f2c230)

**A 16-day daily sales forecast for 1,782 store × product-family series (54 stores, 33 families, 3.0M rows) from an Ecuadorian supermarket chain.** A global LightGBM model is compared with three classical baselines in a leakage-tested rolling-origin backtest. Its accuracy is then translated into inventory terms: excess stock and lost sales.

**[Open the interactive demo →](https://ishmam0ahmed.github.io/retail-demand-forecasting-favorita/)** It lets you walk the product shelves, pick any of the 54 stores, compare forecasts, and set what a lost sale costs to see which forecast stocks the cheapest shelf.

## Headline results

| | Seasonal naive | Best classical (weekday avg) | **LightGBM** |
|---|---|---|---|
| WAPE (lower is better) | 16.9% | 14.8% | **11.9%** |
| RMSLE (Kaggle metric) | 0.554 | 0.468 | **0.388** |
| Bias | −3.1% | +0.6% | **−0.9%** |

- Forecast error (WAPE) is **30% lower than seasonal naive** and **20% lower than the best classical model**. LightGBM wins on every backtest fold, and on 15 of 16 forecast horizons.
- **If stores stock exactly to the forecast**, that is about **688,000 fewer mismatched units per 16-day cycle**: 20% less excess stock and 36% fewer lost sales.
- **Perishables:** 20% less total mismatch and 38% fewer shortfalls, but 2% more excess stock. If waste costs more than a lost sale, forecast a lower quantile for these families instead of the mean (see [Limitations](#limitations-and-next-steps)).

All numbers come from [`results/summary.json`](results/summary.json). The tests in [`tests/`](tests/test_results.py) recompute them from the published forecasts.

![Backtest scores](results/figures/08_backtest_scores.webp)

## The problem

A grocery chain must decide every day how much of each product family to send to each store. Too much means waste, especially for perishables; too little means empty shelves and lost sales. The data is the Kaggle [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) competition: daily unit sales from 2013-01-01 to 2017-08-15, plus promotions, holidays, oil prices, store metadata and transactions. The task is to forecast 2017-08-16 to 2017-08-31.

## Approach

1. **Data checks.** Checked for duplicate keys, missing and negative sales, store opening dates, closed days (Dec 25 filled with 0), and series that never sell (53 series, forecast ≈ 0). See `results/metrics/data_quality_report.csv`.
2. **Exploratory analysis.** Trend, weekday and payday patterns, promotions, holidays, family mix and oil (figures 01–06).
3. **Validation design.** A rolling-origin backtest with **3 non-overlapping 16-day windows** (Jun 29 – Aug 15, 2017). Every forecast uses only data up to its cut-off day. An **automated leakage test** deletes all sales after each cut-off and confirms that none of the 57 features changes.
4. **Baselines.** Seasonal naive (same weekday last week), a weekday average, and ETS (Holt-Winters) per series.
5. **Model.** A **global direct multi-horizon LightGBM**: one model for all series and all 16 horizons. It is trained on 104 weekly forecast origins (back to mid-2015) with features known at the cut-off: recent levels and trends, weekday profiles, last-year values, promotions planned for the target day, holidays, paydays, store and family context, and oil. The target is log1p(sales). Early stopping uses an inner validation window, then the model is refit with ×1.1 rounds.
6. **Evaluation.** RMSLE, WAPE and bias by fold, horizon and family; SHAP explanations; inventory impact.
7. **Final model.** Retrained on all data to produce the 28,512-row test forecast and Kaggle submission.

![Validation design](results/figures/07_validation_design.webp)

## What drives the forecast

Share of total mean |SHAP| by feature group:

| Feature group | Share |
|---|---|
| Recent sales level & trend | 66% |
| Weekly pattern | 19% |
| Promotions | 6% |
| Calendar, paydays & holidays | 3% |
| Store & family context | 3% |
| Last-year seasonality | 2% |
| Oil (macro) and forecast horizon | <1% |

Oil price correlates −0.77 with weekly sales, but the model gives it almost no weight once recent sales are known. Both series trend over time, so the correlation is not a causal link.

![SHAP importance](results/figures/13_feature_importance_shap.webp)

## Key findings from the data

- Total sales grew **2.06×** between 2013 and 2016.
- Weekends sell **+38%** more than Monday–Thursday. Days around paydays (1st, 15th, month end) sell **+8.9%** more.
- A series sells a median **1.3×** more on promotion days. This is an association, not a causal effect.
- "Additional" national holidays lift sales **+34%**, bridge and transferred holidays **+23%**.
- Grocery I (32%), Beverages (20%) and Produce (11%) make up 64% of all units.

## Business impact

Stocking exactly to each forecast, in units per 16-day cycle (backtest average):

| Method | Total mismatch | Excess stock | Lost sales |
|---|---|---|---|
| Seasonal naive | 2,306,183 | 938,788 | 1,367,396 |
| Weekday average | 2,020,160 | 1,051,150 | 969,010 |
| **LightGBM** | **1,618,177** | **747,907** | **870,270** |

![Business impact](results/figures/14_business_impact.webp)

More figures: [error by horizon](results/figures/09_error_by_horizon.webp) · [error by family](results/figures/10_error_by_family.webp) · [actual vs forecast](results/figures/11_backtest_actual_vs_forecast_total.webp) · [example series](results/figures/12_example_series_fold1.webp) · [final forecast](results/figures/15_final_forecast.webp) · [all figures](results/figures/)

## Repository structure

```
├── notebooks/                  Kaggle notebook with saved outputs (runs end to end, finds the data itself)
├── results/
│   ├── SUMMARY.md              readable run summary
│   ├── summary.json            every headline number
│   ├── config.json             all settings and LightGBM parameters
│   ├── metrics/                backtest scores by fold, horizon and family, business impact,
│   │                           leakage test, SHAP importance, data quality, EDA tables
│   ├── forecasts/              backtest forecasts of all methods (gzipped) and the final 16-day forecast
│   ├── figures/                15 figures (EDA, validation, scores, SHAP, impact)
│   └── submission.csv          Kaggle submission
├── src/forecast_metrics.py     WAPE, RMSLE, bias and stock-mismatch functions (standard library only)
├── tests/test_results.py       recomputes the published metrics from the forecasts
└── scripts/
    ├── build_site.py           builds the interactive demo from results/
    └── site_template.html
```

The 27 MB trained model file is not stored in the repository. Running the notebook recreates it in `outputs/model/`.

## Reproduce

**On Kaggle (recommended):** import [`notebooks/retail_demand_forecasting_favorita.ipynb`](notebooks/retail_demand_forecasting_favorita.ipynb) (File → Import notebook), accept the [competition rules](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/rules) once, and click Run All. The notebook finds or downloads the data itself (attached input, `kagglehub`, or a folder set in `FAVORITA_DATA_DIR`). A full run takes about 42 minutes on 4 CPUs. Set the environment variable `FAST_DEV_RUN=1` for a quick code check.

**Check the published results locally:**

```bash
pip install pytest
pytest -q                      # 12 tests: metrics, business impact, forecast files, notebook
python scripts/build_site.py   # builds docs/index.html (the live demo)
```

## Limitations and next steps

- **Mean forecasts are not order quantities.** For perishables, LightGBM slightly over-stocks. A quantile objective (for example the 40th percentile) or a newsvendor cost model would set the order point from the real cost of waste vs a lost sale.
- **Uncertainty.** Prediction intervals from quantile models or conformal prediction would support safety-stock decisions.
- **Hierarchy.** Forecasts are store × family. Reconciling them with store totals and family totals (for example MinT) could add accuracy.
- **The impact estimate is in units, not money.** Margin and shelf-life data would turn it into profit.

## Data and licence

Data: Corporación Favorita via the Kaggle competition [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting), used under the competition rules and not redistributed here. Code: MIT licence.

---

Built by **Ishmam Ahmed** · BSc CSE (Data Science), East West University · [GitHub](https://github.com/Ishmam0Ahmed)
