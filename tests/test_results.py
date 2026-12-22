"""Checks that the published numbers can be reproduced from the published forecasts."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecast_metrics import (  # noqa: E402
    METHODS, PERISHABLE_FAMILIES, read_backtest, score, stock_mismatch, wape, rmsle, bias,
)

RES = ROOT / "results"
SUMMARY = json.loads((RES / "summary.json").read_text())


@pytest.fixture(scope="module")
def backtest():
    return read_backtest(RES / "forecasts" / "backtest_forecasts_all_methods.csv.gz")


def test_metric_functions_on_toy_example():
    y, f = [10, 0, 5], [8, 1, 5]
    assert wape(y, f) == pytest.approx(3 / 15)
    assert bias(y, f) == pytest.approx(-1 / 15)
    assert rmsle([0], [0]) == 0
    m = stock_mismatch(y, f)
    assert (m["excess_stock"], m["lost_sales"], m["mismatch"]) == (1, 2, 3)


def test_backtest_shape(backtest):
    series = {(r["store_nbr"], r["family"]) for r in backtest}
    assert len(series) == SUMMARY["data"]["series"] == 1782
    assert {r["fold"] for r in backtest} == {1, 2, 3}
    assert {r["horizon_day"] for r in backtest} == set(range(1, 17))
    assert len(backtest) == 1782 * 16 * 3


@pytest.mark.parametrize("method", METHODS)
def test_pooled_metrics_reproduce(backtest, method):
    s = score(backtest, method)
    ref = SUMMARY["backtest_pooled"][method]
    for k in ("WAPE", "RMSLE", "Bias"):
        assert s[k] == pytest.approx(ref[k], abs=1e-4), (method, k)


def test_lightgbm_beats_every_baseline(backtest):
    scores = {m: score(backtest, m) for m in METHODS}
    for m in METHODS[:-1]:
        assert scores["LightGBM"]["WAPE"] < scores[m]["WAPE"]
        assert scores["LightGBM"]["RMSLE"] < scores[m]["RMSLE"]


def test_business_impact_reproduces(backtest):
    with open(RES / "metrics" / "business_impact.csv") as fh:
        ref = {r["method"]: r for r in csv.DictReader(fh)}
    for m in ("Seasonal naive", "LightGBM"):
        y = [r["actual"] for r in backtest]
        f = [r[m] for r in backtest]
        got = stock_mismatch(y, f)
        # business_impact.csv reports units per 16-day cycle = pooled total / 3 folds
        assert got["excess_stock"] / 3 == pytest.approx(float(ref[m]["excess_stock"]), rel=1e-6)
        assert got["lost_sales"] / 3 == pytest.approx(float(ref[m]["lost_sales"]), rel=1e-6)
        per = [r for r in backtest if r["family"] in PERISHABLE_FAMILIES]
        gp = stock_mismatch([r["actual"] for r in per], [r[m] for r in per])
        assert gp["mismatch"] / 3 == pytest.approx(float(ref[m]["perishable_mismatch"]), rel=1e-6)


def test_leakage_test_passed():
    assert SUMMARY["validation"]["leakage_test_passed"] is True
    with open(RES / "metrics" / "leakage_test.csv") as fh:
        assert all(int(r["features_changed"]) == 0 for r in csv.DictReader(fh))


def test_final_forecast_file():
    with open(RES / "forecasts" / "test_forecast_2017-08-16_to_2017-08-31.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == SUMMARY["data"]["test_rows"] == 28512
    assert {r["date"] for r in rows} == {f"2017-08-{d}" for d in range(16, 32)}
    vals = [float(r["sales_forecast"]) for r in rows]
    assert min(vals) >= 0
    assert sum(vals) == pytest.approx(SUMMARY["final_forecast_total_units"], rel=1e-6)
    with open(RES / "submission.csv") as fh:
        sub = list(csv.DictReader(fh))
    assert [s["id"] for s in sub] == [r["id"] for r in rows]


def test_shap_groups_sum_to_one():
    share = SUMMARY["feature_group_share"]
    assert sum(share.values()) == pytest.approx(1.0, abs=0.01)
    assert max(share, key=share.get) == "Recent sales level & trend"


def test_notebook_is_published_and_clean():
    nb = json.loads((ROOT / "notebooks" / "retail_demand_forecasting_favorita.ipynb").read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code, "notebook has no code cells"
    assert not any(o.get("output_type") == "error" for c in code for o in c.get("outputs", []))
    src = "\n".join("".join(c["source"]) for c in code)
    cfg = json.loads((RES / "config.json").read_text())
    for key in ("horizon_days", "n_backtest_folds", "n_train_origins"):
        assert f'"{key}": {cfg[key]}' in src, key
