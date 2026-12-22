"""Forecast accuracy and inventory metrics used in this project.

Pure standard-library Python so the tests and the website build run anywhere
(no pandas or numpy needed). The notebook computes the same numbers with numpy.
"""
from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

METHODS = ["Seasonal naive", "Weekday average", "ETS (Holt-Winters)", "LightGBM"]

PERISHABLE_FAMILIES = {
    "BREAD/BAKERY", "DAIRY", "DELI", "EGGS", "MEATS",
    "POULTRY", "PREPARED FOODS", "PRODUCE", "SEAFOOD",
}


def wape(actual: Sequence[float], forecast: Sequence[float]) -> float:
    """Weighted absolute percentage error: sum|y - f| / sum(y)."""
    den = sum(actual)
    return sum(abs(a - max(f, 0.0)) for a, f in zip(actual, forecast)) / den if den else float("nan")


def rmsle(actual: Sequence[float], forecast: Sequence[float]) -> float:
    """Root mean squared log error (the Kaggle competition metric)."""
    n = len(actual)
    s = sum((math.log1p(max(f, 0.0)) - math.log1p(a)) ** 2 for a, f in zip(actual, forecast))
    return math.sqrt(s / n) if n else float("nan")


def bias(actual: Sequence[float], forecast: Sequence[float]) -> float:
    """Signed bias: sum(f - y) / sum(y). Negative = under-forecasting."""
    den = sum(actual)
    return sum(max(f, 0.0) - a for a, f in zip(actual, forecast)) / den if den else float("nan")


def stock_mismatch(actual: Sequence[float], forecast: Sequence[float]) -> Dict[str, float]:
    """Units of excess stock and lost sales if a store stocks exactly the forecast."""
    excess = sum(max(max(f, 0.0) - a, 0.0) for a, f in zip(actual, forecast))
    lost = sum(max(a - max(f, 0.0), 0.0) for a, f in zip(actual, forecast))
    return {"excess_stock": excess, "lost_sales": lost, "mismatch": excess + lost}


def read_backtest(path: str | Path) -> List[dict]:
    """Read the (optionally gzipped) backtest forecast file into a list of dict rows."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            r["fold"] = int(r["fold"])
            r["store_nbr"] = int(r["store_nbr"])
            r["horizon_day"] = int(r["horizon_day"])
            r["actual"] = float(r["actual"])
            for m in METHODS:
                r[m] = float(r[m])
            rows.append(r)
    return rows


def score(rows: Iterable[dict], method: str) -> Dict[str, float]:
    rows = list(rows)
    y = [r["actual"] for r in rows]
    f = [r[method] for r in rows]
    return {"WAPE": wape(y, f), "RMSLE": rmsle(y, f), "Bias": bias(y, f)}
