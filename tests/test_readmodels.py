"""Read models (ADR-0003 #28): the API and the dashboard show the same live record."""
import pandas as pd

from src import config as C
from src import readmodels, serving


def _track():
    return pd.DataFrame({"delivery_day": ["2026-12-01", "2026-12-02", "2026-12-03"], "hours": [24, 24, 24],
                         "mae_model": [10.0, 50.0, 20.0], "mae_naive": [20.0, 40.0, 30.0], "bias": [1.0, 2.0, 3.0],
                         "coverage_10_90": [0.8, 0.7, 0.9]})


def test_gap_days_are_left_out():
    fl = pd.DataFrame({"delivery_day": ["2026-12-02"] * 24, "price_gap_hours": 5, "is_live": True, "model_used": "ensemble"})
    excl = readmodels.excluded_days(fl, {"excluded_days": ["2026-11-30"]})
    assert excl == {"2026-12-02", "2026-11-30"}
    r = readmodels.live_record(_track(), excl, fl)
    assert r["days"] == 2 and r["all_days"] == 3 and r["excluded"] == ["2026-12-02"]
    assert r["mae"] == 15.0 and r["mae_naive"] == 25.0 and abs(r["skill"] - 0.4) < 1e-12 and r["closer"] == 2


def test_backup_days_are_counted_and_named():
    fl = pd.DataFrame({"delivery_day": ["2026-12-03"] * 24, "is_live": True, "model_used": "naive"})
    assert readmodels.live_record(_track(), set(), fl)["backup_days"] == ["2026-12-03"]


def test_api_and_dashboard_agree_on_the_published_files():
    rec = readmodels.read_live_record(C.REPORTS)
    api = serving.track_record()
    if rec is None:
        assert not api["available"] or api.get("n_days", 0) == 0
        return
    assert api["n_days"] == rec["days"] and abs(api["totals"]["mae_model"] - rec["mae"]) < 1e-3
    assert api["excluded_days"] == rec["excluded"]
