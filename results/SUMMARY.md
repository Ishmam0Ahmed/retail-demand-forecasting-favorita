# Retail Demand Forecasting: Corporación Favorita: run summary

Run finished 2026-12-22 07:07:34 UTC in 41.6 minutes (Kaggle, 4 CPUs).

## Headline
**Forecast error (WAPE) down 30% vs seasonal naive (16.9% -> 11.9%). Stocking to forecast, that is about 688k fewer mismatched units per 16-day cycle (20% less excess stock, 36% fewer lost sales). Perishables: 20% less total mismatch (38% fewer shortfalls, 2% more excess stock).**

## Data
- 3,000,888 training rows, 1,782 series (54 stores x 33 product families)
- Train 2013-01-01 to 2017-08-15; forecast 2017-08-16 to 2017-08-31 (16 days)
- Data source in this run: already attached under /kaggle/input

## Validation
Rolling-origin backtest, 3 non-overlapping 16-day folds: 2017-07-31 -> 2017-08-15, 2017-07-15 -> 2017-07-30, 2017-06-29 -> 2017-07-14.
Automated leakage test: PASSED (features identical after deleting all sales after the origin).

## Backtest results (all folds pooled)
| Method | RMSLE | WAPE | Bias | RMSLE vs naive | WAPE vs naive |
|---|---|---|---|---|---|
| LightGBM | 0.3882 | 11.88% | -0.90% | -29.9% | -29.8% |
| ETS (Holt-Winters) | 0.4298 | 16.61% | -3.45% | -22.4% | -1.9% |
| Weekday average | 0.4684 | 14.83% | +0.60% | -15.4% | -12.4% |
| Seasonal naive | 0.5539 | 16.92% | -3.15% | +0.0% | +0.0% |

## Business impact (stocking exactly to forecast, units per 16-day cycle)
| Method | Total mismatch | Excess stock | Lost sales | Perishables: mismatch | Perishables: excess | Perishables: shortfall |
|---|---|---|---|---|---|---|
| Seasonal naive | 2,306,183 | 938,788 | 1,367,396 | 545,820 | 242,794 | 303,026 |
| Weekday average | 2,020,160 | 1,051,150 | 969,010 | 512,954 | 311,624 | 201,330 |
| LightGBM | 1,618,177 | 747,907 | 870,270 | 435,541 | 248,836 | 186,705 |

> Trade-off for perishables: LightGBM over-forecasts a little more often than the naive rule but cuts total mismatch. If waste costs more than a lost sale, forecast a lower quantile for these families (LightGBM objective='quantile') instead of the mean.


## Key EDA findings
- Total sales grew 2.06x between 2013-2016.
- Weekends (Sat-Sun) sell +38% vs Monday-Thursday.
- Days around paydays (1st, 2nd, 15th, 16th, month end) sell +8.9% vs other days.
- A series sells a median 1.3x more on promotion days (association, not causal).
- National holidays/events vs normal weeks (median): Additional +34%, Bridge +23%, Transfer +23%, Holiday +8%, Event +3%, Work Day -4%.
- Top 3 families = GROCERY I 32%, BEVERAGES 20%, PRODUCE 11% of all sales.
- Weekly sales vs oil price correlation: -0.77 (both trend over time; not causal).

## What drives the forecast (share of mean |SHAP|)
- Recent sales level & trend: 66%
- Weekly pattern: 19%
- Promotions: 6%
- Calendar, paydays & holidays: 3%
- Store & family context: 3%
- Last-year seasonality: 2%
- Oil (macro): 0%
- Forecast horizon: 0%

## Resume bullets
- Built a 16-day demand forecast for 1,782 store x product-family series (54 stores, 33 families, 3.0M rows) with a global LightGBM model and leakage-tested rolling-origin backtesting.
- Cut forecast error (WAPE) by 30% vs a seasonal-naive baseline and 20% vs the best classical model (Weekday average); RMSLE 0.388 vs 0.554.
- Translated accuracy into inventory terms: stocking to forecast means about 688k fewer mismatched units per 16-day cycle vs the naive baseline (20% less excess stock, 36% fewer lost sales).

## Runtime by step (seconds)
- setup: 7.5
- load_data: 3.6
- quality_checks: 1.6
- reshape: 1.5
- eda: 3.3
- validation_design: 0.3
- features: 0.2
- leakage_test: 0.7
- baselines: 343.9
- lightgbm_backtest: 1224.7
- evaluation: 3.5
- explainability: 77.8
- business_impact: 0.6
- final_model: 827.6
- export: 0.7
