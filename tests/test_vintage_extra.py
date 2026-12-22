"""B1: the delivery day's other inputs (weather forecast, capacities, fuels, regional forecasts) are recorded as seen."""
import numpy as np
import pandas as pd

from src import asof, vintage
from src import config as C


def _h(wfc=10.0, ntc=500.0):
    idx = pd.date_range("2026-12-06 23:00", periods=48, freq="h", tz="UTC")          # D-1 and D (D = 8 Dec, Brussels)
    return pd.DataFrame({"price_BG": 100.0, "load_forecast": 5000.0, "wfc_temp_sofia": wfc, "ntc_RO_to_BG": ntc,
                         "fuel_ttf_eur_mwh": 30.0, "reg_load_fc_RO": np.nan, "load_actual": 1.0}, index=idx)


D_START, D_END = pd.Timestamp("2026-12-07 23:00", tz="UTC"), pd.Timestamp("2026-12-08 23:00", tz="UTC")


def test_snapshot_takes_the_other_inputs_of_the_delivery_day_only():
    s = vintage.snapshot_extra(_h(), D_START, D_END)
    assert set(s["series"]) == {"wfc_temp_sofia", "ntc_RO_to_BG", "fuel_ttf_eur_mwh"}        # NaN and non-inputs left out
    assert s["timestamp_utc"].min() == D_START and s["timestamp_utc"].max() == D_END - pd.Timedelta(hours=1)


def test_runs_append_revisions_to_one_file_per_day_and_asof_replays_them(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REPORTS", tmp_path)
    monkeypatch.setattr(vintage, "OUT", tmp_path / "input_vintage.csv")
    t1, t2 = pd.Timestamp("2026-12-07 06:00", tz="UTC"), pd.Timestamp("2026-12-07 09:00", tz="UTC")
    r1 = vintage.record(_h(wfc=10.0), D_START, D_END, t1)
    r2 = vintage.record(_h(wfc=12.0), D_START, D_END, t2)                 # the weather model ran again; capacities unchanged
    assert r1["other_new"] == 3 * 24 and r2["other_new"] == 0 and r2["other_revised"] == 24
    files = list((tmp_path / "vintage").glob("*.parquet"))
    assert [f.name for f in files] == ["2026-12-08.parquet"]
    d = vintage.read()
    assert {"price_BG", "load_forecast", "wfc_temp_sofia"} <= set(d["series"])
    early = asof.replay(_h(wfc=99.0), pd.Timestamp("2026-12-07 07:00", tz="UTC"), d)
    late = asof.replay(_h(wfc=99.0), pd.Timestamp("2026-12-07 10:00", tz="UTC"), d)
    day = (early.index >= D_START) & (early.index < D_END)
    assert (early.loc[day, "wfc_temp_sofia"] == 10.0).all() and (late.loc[day, "wfc_temp_sofia"] == 12.0).all()
    assert (early.loc[~day, "wfc_temp_sofia"] == 99.0).all()             # hours the record does not cover stay as they are


def test_an_unchanged_rerun_does_not_rewrite_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REPORTS", tmp_path)
    monkeypatch.setattr(vintage, "OUT", tmp_path / "input_vintage.csv")
    vintage.record(_h(), D_START, D_END, pd.Timestamp("2026-12-07 06:00", tz="UTC"))
    f = tmp_path / "vintage" / "2026-12-08.parquet"
    before = f.stat().st_mtime_ns
    r = vintage.record(_h(), D_START, D_END, pd.Timestamp("2026-12-07 09:00", tz="UTC"))
    assert r["other_new"] == r["other_revised"] == 0 and f.stat().st_mtime_ns == before


def test_the_other_inputs_are_kept_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REPORTS", tmp_path)
    monkeypatch.setattr(vintage, "OUT", tmp_path / "input_vintage.csv")
    vintage.record(_h(wfc=10.123456789), D_START, D_END, pd.Timestamp("2026-12-07 06:00", tz="UTC"))
    d = vintage.read()
    assert (d.loc[d["series"] == "wfc_temp_sofia", "value"] == 10.123456789).all()
