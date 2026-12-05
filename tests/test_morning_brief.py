"""Morning brief: every number comes from the files, windows and labels are right, optional parts drop out cleanly."""
import numpy as np
import pandas as pd

from src import morning_brief as M

SHAPE = np.r_[np.full(6, 50.0), np.full(12, 100.0), np.full(6, 300.0)]


def _nd(forecast=SHAPE, spike=None, gap=0) -> pd.DataFrame:
    hrs = [f"2026-12-05 {h:02d}:00" for h in range(24)]
    return pd.DataFrame({"time_local": hrs, "delivery_day": "2026-12-05", "forecast_eur_mwh": forecast,
                         "p10_eur_mwh": forecast - 20, "p90_eur_mwh": forecast + 40,
                         "spike_probability": np.zeros(24) if spike is None else spike, "price_gap_hours": gap,
                         "generated_at": "2026-12-04 07:32", "model_trained_until": "2026-12-02"})


def _d(lines):
    return dict(lines)


def test_levels_and_windows_come_from_the_forecast():
    d = _d(M.compose(_nd()))
    assert d["title"] == "BG day-ahead · delivery Sat 05 Dec 2026"
    assert "base €138/MWh (80 % band €118–178)" in d["Tomorrow"] and "high €300 at 18:00" in d["Tomorrow"]
    assert d["Cheapest / dearest 3 h"] == "00:00–03:00 (€50) · 18:00–21:00 (€300)"
    assert d["Spike risk"].startswith("low (0%")
    assert "Data gap" not in d and "Confidence" not in d and "Battery on live forecasts" not in d


def test_a_window_ending_at_midnight_reads_00_00():
    f = np.full(24, 100.0)
    f[21:] = 10.0
    f[:3] = 300.0
    d = _d(M.compose(_nd(forecast=f)))
    assert d["Cheapest / dearest 3 h"] == "21:00–00:00 (€10) · 00:00–03:00 (€300)"


def test_spike_risk_gap_and_confidence_lines():
    spike = np.zeros(24)
    spike[19] = 0.62
    alarm = {"status": "retest", "skill": 0.08, "days": 22, "backtest_skill": 0.263, "coverage": 0.61}
    d = _d(M.compose(_nd(spike=spike, gap=3), alarm=alarm))
    assert d["Spike risk"] == "high (62% in the riskiest hour, 19:00)"
    assert d["Data gap"].startswith("3 of the last 72")
    assert d["Confidence"] == "re-test: live skill +8% vs naive over 22 days (back-test 26%), band held 61% of hours (target 80 %)"


def test_last_scored_day_skips_excluded_days_and_reads_the_sign_of_the_error():
    track = pd.DataFrame({"delivery_day": ["2026-12-02", "2026-12-03"], "mae_model": [20.0, 90.0], "mae_naive": [30.0, 60.0],
                          "bias": [-12.0, 80.0]})
    d = _d(M.compose(_nd(), track=track, excluded={"2026-12-03"}))
    assert d["Last scored day"] == "Wed 02 Dec: error €20 vs naive €30 (closer than naive), forecast too high by €12 on average"
    d = _d(M.compose(_nd(), track=track))
    assert "(further than naive), forecast too low by €80" in d["Last scored day"]


def test_markdown_and_text_carry_the_same_lines():
    battery = {"forecast_eur": 2520.4, "days": 22, "capture": 0.52, "naive_eur": 1918.0}
    lines = M.compose(_nd(), battery=battery)
    md, txt = M.to_markdown(lines), M.to_text(lines)
    assert md.startswith("<!-- brief:2026-12-05 -->\n### BG day-ahead") and txt.startswith("BG day-ahead") and "- **Battery on live forecasts:** €2,520 per MW over 22 days = 52%" in md
    assert "• Battery on live forecasts: €2,520" in txt and M.APP_URL in md and M.APP_URL in txt
    assert "not trading advice" in md and "not trading advice" in txt


def test_a_backup_forecast_is_named_and_has_no_spike_risk():
    nd = _nd(spike=np.full(24, np.nan))
    nd["model_used"], nd["backup_source_day"] = "naive", "2026-12-03"
    d = _d(M.compose(nd))
    assert "copies the BG prices of 2026-12-03" in d["Backup forecast"]
    assert d["Spike risk"] == "not available with the backup forecast"


def test_the_run_line_appears_only_when_something_went_wrong():
    ok = {"status": "ok", "delivery_day": "2026-12-05", "parts": []}
    bad = {"status": "degraded", "delivery_day": "2026-12-05",
           "parts": [{"run_name": "predict_next_day", "steps": [{"name": "shadow forecasts", "status": "failed", "error_type": "KeyError"},
                                                               {"name": "forecast", "status": "ok", "error_type": ""}]}]}
    assert "Run" not in _d(M.compose(_nd(), run=ok))
    assert _d(M.compose(_nd(), run=bad))["Run"] == "degraded: 2 steps: 1 ok, 1 failed (shadow forecasts: KeyError)"
    assert "Run" not in _d(M.compose(_nd(), run={**bad, "delivery_day": "2026-12-04"}))     # an older run is not this one
    nd = _nd()
    nd["model_used"] = "lightgbm"
    assert _d(M.compose(nd))["Model"].startswith("lightgbm alone")
