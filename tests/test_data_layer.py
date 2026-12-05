"""Data layer (ADR-0003 #6, #18, #19, #21): contracts, as-of view, source quality gates, train/live skew."""
import numpy as np
import pandas as pd
import pytest

from src import asof, clock, contracts, quality, skew


# ------------------------------------------------------------------ contracts
def _fc(n=24, model="ensemble"):
    idx = pd.date_range("2026-12-05 23:00", periods=n, freq="1h", tz="UTC", name="timestamp_utc")
    f = np.linspace(80, 160, n)
    return pd.DataFrame({"time_local": "x", "delivery_day": "2026-12-06", "forecast_eur_mwh": f, "p10_eur_mwh": f - 10,
                         "p90_eur_mwh": f + 10, "spike_probability": 0.05 if model != "naive" else np.nan,
                         "model_used": model, "generated_at": "2026-12-05 07:00"}, index=idx)


def test_a_good_forecast_keeps_its_contract():
    assert contracts.check("forecast_next_day.csv", _fc()) == []
    assert contracts.check("forecast_next_day.csv", _fc(model="naive")) == []      # no spike model in the backup
    assert contracts.check("forecast_next_day.csv", _fc(n=23)) == []               # spring clock change


def test_broken_forecasts_are_named():
    d = _fc()
    d.iloc[0, d.columns.get_loc("p10_eur_mwh")] = 999
    d.iloc[1, d.columns.get_loc("forecast_eur_mwh")] = np.nan
    d["model_used"] = "magic"
    problems = contracts.check("forecast_next_day.csv", d)
    assert any("p10_eur_mwh above forecast_eur_mwh" in p for p in problems)
    assert any("not a finite number" in p for p in problems) and any("unexpected values" in p for p in problems)
    assert contracts.check("forecast_next_day.csv", _fc(n=20))[0].startswith("20 rows")
    assert contracts.check("forecast_next_day.csv", _fc().drop(columns="model_used")) == ["missing columns ['model_used']"]
    with pytest.raises(contracts.ContractError):
        contracts.require("forecast_next_day.csv", _fc(n=20))
    assert contracts.check("no_contract.csv", pd.DataFrame()) == []


# ------------------------------------------------------------------ as-of view
def _vintages():
    t = pd.Timestamp("2026-12-04 10:00", tz="UTC")
    return pd.DataFrame([
        {"series": "price_BG", "timestamp_utc": t, "value": 100.0, "seen_at_utc": pd.Timestamp("2026-12-04 12:00", tz="UTC"), "revision": 0},
        {"series": "price_BG", "timestamp_utc": t, "value": 110.0, "seen_at_utc": pd.Timestamp("2026-12-05 06:00", tz="UTC"), "revision": 1},
        {"series": "price_BG", "timestamp_utc": t + pd.Timedelta(hours=1), "value": 90.0,
         "seen_at_utc": pd.Timestamp("2026-12-05 09:00", tz="UTC"), "revision": 0},                       # published late
    ])


def test_view_shows_what_was_known_then():
    v = _vintages()
    early = asof.view("2026-12-05 05:00", v)
    assert early.loc[pd.Timestamp("2026-12-04 10:00", tz="UTC"), "price_BG"] == 100.0 and len(early) == 1
    later = asof.view("2026-12-05 10:00", v)
    assert later["price_BG"].tolist() == [110.0, 90.0]
    assert asof.view("2026-12-01", v).empty


def test_replay_hides_late_values_and_undoes_revisions():
    idx = pd.date_range("2026-12-04 09:00", periods=4, freq="1h", tz="UTC")
    h = pd.DataFrame({"price_BG": [1.0, 110.0, 90.0, 4.0], "load_forecast": 5.0}, index=idx)
    r = asof.replay(h, "2026-12-05 05:00", _vintages())
    assert r["price_BG"].tolist()[0] == 1.0 and r["price_BG"].tolist()[1] == 100.0
    assert np.isnan(r["price_BG"].tolist()[2]) and r["price_BG"].tolist()[3] == 4.0 and (r["load_forecast"] == 5.0).all()
    assert len(asof.late(_vintages(), deadline_hours=12)) == 1


# ------------------------------------------------------------------ quality gates
def _h(price=100.0):
    d_start, d_end = clock.day_bounds("2026-12-06")
    idx = pd.date_range(d_start - pd.Timedelta(days=8), d_end, freq="1h", inclusive="left")
    rng = np.random.default_rng(1)
    h = pd.DataFrame({"price_BG": price + rng.normal(0, 5, len(idx)), "load_forecast": 4000 + rng.normal(0, 50, len(idx)),
                      "wind_forecast": 300 + rng.normal(0, 20, len(idx)).clip(-250), "solar_forecast": 0.0 + rng.uniform(0, 1, len(idx))},
                     index=idx)
    return h, d_start, d_end


def test_quality_passes_normal_inputs(tmp_path):
    h, a, b = _h()
    q = quality.gate(h, a, b, out=tmp_path / "q.csv")
    assert set(q["status"]) == {"ok"} and quality.clean_counts(q)["ok"] == 4


def test_impossible_values_close_the_gate(tmp_path):
    h, a, b = _h()
    h.loc[h.index >= a, "load_forecast"] = -5.0
    with pytest.raises(quality.QualityGateError, match="load_forecast"):
        quality.gate(h, a, b, out=tmp_path / "q.csv")
    assert pd.read_csv(tmp_path / "q.csv").set_index("series").loc["load_forecast", "status"] == "fail"


def test_stuck_feed_and_gaps_only_warn(tmp_path):
    h, a, b = _h()
    h.loc[(h.index < a) & (h.index >= a - pd.Timedelta(hours=20)), "price_BG"] = 77.0
    h.loc[h.index >= a, "solar_forecast"] = np.nan
    q = quality.gate(h, a, b, out=tmp_path / "q.csv").set_index("series")
    assert q.loc["price_BG", "status"] == "warn" and "same value" in q.loc["price_BG", "note"]
    assert q.loc["solar_forecast", "status"] == "warn"


# ------------------------------------------------------------------ skew
def test_skew_flags_missing_and_shifted_features(tmp_path):
    days = pd.date_range("2026-10-01", "2026-12-06", freq="D")
    rows = pd.DataFrame({"delivery_day": np.repeat(days, 24)})
    rng = np.random.default_rng(0)
    rows["ok"] = rng.normal(0, 1, len(rows))
    rows["shifted"] = rng.normal(0, 1, len(rows))
    rows["gone"] = rng.normal(0, 1, len(rows))
    live = rows["delivery_day"] == pd.Timestamp("2026-12-06")
    rows.loc[live, "shifted"] += 50
    rows.loc[live, "gone"] = np.nan
    res = skew.check(rows, ["ok", "shifted", "gone"], "2026-12-04", pd.Timestamp("2026-12-06"), out=tmp_path / "s.csv")
    assert res["flagged"] == 2 and set(res["flagged_names"]) == {"shifted", "gone"}
    again = skew.check(rows, ["ok", "shifted", "gone"], "2026-12-04", pd.Timestamp("2026-12-06"), out=tmp_path / "s.csv")
    assert again["flagged"] == 2 and len(pd.read_csv(tmp_path / "s.csv")) == 2      # one copy per day


def test_night_zeros_in_solar_are_not_a_stuck_feed(tmp_path):
    h, a, b = _h()
    night = (h.index.tz_convert("Europe/Sofia").hour < 7) | (h.index.tz_convert("Europe/Sofia").hour >= 17)
    h.loc[night, "solar_forecast"] = 0.0
    q = quality.gate(h, a, b, out=tmp_path / "q.csv").set_index("series")
    assert q.loc["solar_forecast", "status"] == "ok"
