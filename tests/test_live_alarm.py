"""The pre-set live alarm (src/live_alarm.py) and the Excel export of the forecast."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import live_alarm as A


def _tr(n, model, naive, cover, start="2026-11-01"):
    days = pd.date_range(start, periods=n, freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame({"delivery_day": days, "hours": 24, "mae_model": model, "mae_naive": naive, "coverage_10_90": cover})


def test_collecting_until_enough_days():
    assert A.evaluate(_tr(10, 30.0, 40.0, 0.8))["status"] == "collecting"


def test_ok_watch_and_retest():
    rng = np.random.default_rng(1)
    assert A.evaluate(_tr(30, 30 + rng.normal(0, 3, 30), 40 + rng.normal(0, 3, 30), 0.8))["status"] == "ok"
    assert A.evaluate(_tr(30, 30 + rng.normal(0, 3, 30), 40 + rng.normal(0, 3, 30), 0.73))["status"] == "watch"
    r = A.evaluate(_tr(30, 30 + rng.normal(0, 3, 30), 40 + rng.normal(0, 3, 30), 0.6))
    assert r["status"] == "retest" and "coverage" in r["reason"]
    r = A.evaluate(_tr(30, 50 + rng.normal(0, 3, 30), 40 + rng.normal(0, 3, 30), 0.8))
    assert r["status"] == "retest" and r["skill_ci95"][1] < 0


def test_excluded_days_and_window():
    tr = _tr(40, 30.0, 40.0, 0.8)
    tr.loc[tr.index[-1], ["mae_model", "coverage_10_90"]] = [500.0, 0.0]          # a data-gap day must not count
    r = A.evaluate(tr, {tr["delivery_day"].iloc[-1]})
    assert r["status"] == "ok" and r["days"] == A.WINDOW and r["excluded_days"] == [tr["delivery_day"].iloc[-1]]


def test_excel_export_has_every_sheet():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    import theme as T
    data = T.excel_bytes({"Hourly": pd.DataFrame({"a": [1, 2]}), "About": pd.DataFrame({"Item": ["x"], "Value": [1]})})
    book = pd.read_excel(io.BytesIO(data), sheet_name=None)
    assert list(book) == ["Hourly", "About"] and book["Hourly"]["a"].tolist() == [1, 2]
