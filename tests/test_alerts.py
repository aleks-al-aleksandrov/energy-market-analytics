"""H1: alerts on conditions lead the morning brief."""
import json

import numpy as np
import pandas as pd

from src import alerts as A
from src import config as C
from src import morning_brief as M

SHAPE = np.r_[np.full(6, 50.0), np.full(12, 100.0), np.full(6, 300.0)]


def _nd(forecast=SHAPE, spike=None, used="ensemble"):
    hrs = [f"2026-12-05 {(h + 1) % 24:02d}:00" for h in range(24)]       # a delivery day starts at 01:00 Sofia time
    return pd.DataFrame({"time_local": hrs, "delivery_day": "2026-12-05", "forecast_eur_mwh": forecast,
                         "p10_eur_mwh": forecast - 20, "p90_eur_mwh": forecast + 40, "model_used": used,
                         "spike_probability": np.zeros(24) if spike is None else spike,
                         "generated_at": "2026-12-04 07:32", "model_trained_until": "2026-12-02"})


def test_a_quiet_day_has_no_alerts_and_the_brief_is_unchanged():
    nd = _nd()
    assert A.check(nd) == []
    assert M.compose(nd, alerts=[]) == M.compose(nd)


def test_spike_and_price_alerts_name_the_periods():
    sp = np.zeros(24)
    sp[[17, 18]] = [0.35, 0.42]                                         # positions 17, 18 = Sofia 18-19 and 19-20
    got = {a["kind"]: a["text"] for a in A.check(_nd(spike=sp), price_above=320, price_below=35)}
    assert set(got) == {"spike", "above", "below"}
    assert "42%" in got["spike"] and "18–20" in got["spike"]
    assert "€320" in got["above"] and "in 19–01" in got["above"] and "the forecast itself" not in got["above"]
    assert got["below"].startswith("the 80 % band reaches down to €35") and "01–07" in got["below"]


def test_the_forecast_itself_crossing_is_said():
    got = A.check(_nd(), price_above=250)
    assert "the forecast itself is above it in 19–01" in got[0]["text"]


def test_a_backup_is_an_alert_but_the_brief_names_it_only_once():
    nd = _nd(used="naive")
    al = A.check(nd)
    assert [a["kind"] for a in al] == ["backup"]
    lines = M.compose(nd, alerts=al)
    assert not [k for k, _ in lines if k == "Alert"] and "alert" not in dict(lines)["title"]


def test_alerts_lead_the_brief_and_the_title_counts_them():
    sp = np.zeros(24)
    sp[5] = 0.5
    lines = M.compose(_nd(spike=sp), alerts=A.check(_nd(spike=sp), price_above=320))
    assert lines[1][1].endswith("· 2 alerts") and [k for k, _ in lines[2:4]] == ["Alert", "Alert"]
    assert "Alert:" in M.to_text(lines) and "**Alert:**" in M.to_markdown(lines)


def test_run_reads_thresholds_and_writes_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REPORTS", tmp_path)
    monkeypatch.setenv("ALERT_PRICE_ABOVE", "320")
    monkeypatch.setenv("ALERT_PRICE_BELOW", "not a number")
    al = A.run(_nd())
    saved = json.loads((tmp_path / "alerts.json").read_text())
    assert [a["kind"] for a in al] == ["above"] and saved["thresholds"]["price_below"] is None
    assert saved["thresholds"]["price_above"] == 320 and saved["alerts"] == al


def test_runs_merge_and_wrap_midnight():
    assert A._runs([16, 17, 18, 22]) == "16–19, 22–23"
    assert A._runs([22, 23, 0]) == "22–01"
