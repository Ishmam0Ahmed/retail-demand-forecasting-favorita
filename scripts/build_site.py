"""Build the interactive demo page (docs/index.html) from the published results.

Standard library only. Aggregates the backtest and final forecasts into small
series (all stores, each product family, each store), adds the metric tables,
and embeds everything as JSON into scripts/site_template.html.

    python scripts/build_site.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forecast_metrics import METHODS, PERISHABLE_FAMILIES, read_backtest, wape  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "docs"


def r1(x):
    return round(x, 1)


def main():
    summary = json.loads((RES / "summary.json").read_text())
    bt = read_backtest(RES / "forecasts" / "backtest_forecasts_all_methods.csv.gz")

    with open(RES / "forecasts" / "test_forecast_2017-08-16_to_2017-08-31.csv") as fh:
        fut = list(csv.DictReader(fh))

    bt_dates = sorted({r["date"] for r in bt})
    fut_dates = sorted({r["date"] for r in fut})
    di = {d: i for i, d in enumerate(bt_dates)}
    fi = {d: i for i, d in enumerate(fut_dates)}

    def blank(n):
        return [0.0] * n

    # key -> {"actual": [...], method: [...], "future": [...]}
    agg = defaultdict(lambda: {**{k: blank(len(bt_dates)) for k in ["actual"] + METHODS},
                               "future": blank(len(fut_dates))})
    for r in bt:
        i = di[r["date"]]
        for key in ("ALL", "F:" + r["family"], "S:" + str(r["store_nbr"])):
            a = agg[key]
            a["actual"][i] += r["actual"]
            for m in METHODS:
                a[m][i] += max(r[m], 0.0)
    for r in fut:
        i = fi[r["date"]]
        v = float(r["sales_forecast"])
        for key in ("ALL", "F:" + r["family"], "S:" + str(r["store_nbr"])):
            agg[key]["future"][i] += v

    series = {k: {kk: [r1(x) for x in vv] for kk, vv in v.items()} for k, v in agg.items()}

    # Per-family and per-store accuracy (row level, not aggregated)
    by = defaultdict(list)
    for r in bt:
        by["F:" + r["family"]].append(r)
        by["S:" + str(r["store_nbr"])].append(r)
    total_units = sum(r["actual"] for r in bt)
    families, stores = [], []
    for key, rows in sorted(by.items()):
        y = [r["actual"] for r in rows]
        rec = {
            "units": round(sum(y)),
            "share": sum(y) / total_units,
            "wape": {m: wape(y, [r[m] for r in rows]) for m in ("Seasonal naive", "LightGBM")},
        }
        if key.startswith("F:"):
            rec["name"] = key[2:]
            rec["perishable"] = rec["name"] in PERISHABLE_FAMILIES
            families.append(rec)
        else:
            rec["store"] = int(key[2:])
            stores.append(rec)
    families.sort(key=lambda r: -r["share"])
    stores.sort(key=lambda r: r["store"])

    with open(RES / "metrics" / "error_by_horizon.csv") as fh:
        horizon = defaultdict(list)
        for r in csv.DictReader(fh):
            horizon[r["method"]].append(float(r["WAPE"]))
    with open(RES / "metrics" / "business_impact.csv") as fh:
        impact = {r["method"]: {k: float(v) for k, v in r.items() if k != "method"} for r in csv.DictReader(fh)}
    with open(RES / "metrics" / "backtest_metrics_by_fold.csv") as fh:
        folds = defaultdict(dict)
        for r in csv.DictReader(fh):
            folds[r["method"]][int(r["fold"])] = {"WAPE": float(r["WAPE"]), "RMSLE": float(r["RMSLE"])}

    data = {
        "methods": METHODS,
        "btDates": bt_dates,
        "futDates": fut_dates,
        "foldStarts": sorted({r["date"] for r in bt if r["horizon_day"] == 1}),
        "series": series,
        "families": families,
        "stores": stores,
        "pooled": summary["backtest_pooled"],
        "folds": folds,
        "horizon": horizon,
        "impact": impact,
        "headline": summary["headline"],
        "groups": summary["feature_group_share"],
        "eda": summary["eda_findings"],
        "data": summary["data"],
        "validation": summary["validation"],
        "training": summary["lightgbm_training"],
        "finalTotal": summary["final_forecast_total_units"],
        "runtime": summary["runtime_minutes"],
    }

    tpl = (ROOT / "scripts" / "site_template.html").read_text()
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_text(html)
    (OUT / ".nojekyll").write_text("")
    print(f"wrote {OUT / 'index.html'} ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
