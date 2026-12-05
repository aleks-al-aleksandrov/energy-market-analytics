"""ENTSOG gas flows: parsing, the D-3 lag (no look-ahead), and the vintage log that records revisions."""
import numpy as np
import pandas as pd

from src import entsog as E


def _row(day, point, direction, value, updated, op="BG-TSO-0001"):
    return {"operatorKey": op, "pointKey": point, "directionKey": direction, "periodFrom": f"{day}T06:00:00+01:00",
            "value": value, "lastUpdateDateTime": updated, "flowStatus": "Confirmed"}


def test_parse_maps_points_converts_units_and_keeps_the_latest_revision():
    payload = {"operationalData": [
        _row("2026-12-01", "FNC-00207", "exit", 120_000_000, "2026-12-02T10:20:00+01:00"),
        _row("2026-12-01", "FNC-00207", "exit", 122_000_000, "2026-12-03T12:20:00+01:00"),      # later revision wins
        _row("2026-12-01", "UGS-00019", "entry", 43_000_000, "2026-12-02T10:20:00+01:00"),
        _row("2026-12-01", "ITP-00041", "entry", 60_000_000, "2026-12-02T10:20:00+01:00"),       # not a tracked series
        _row("2026-12-01", "FNC-00016", "exit", "", "2025-02-20T14:01:49+01:00"),                # empty value dropped
    ]}
    p = E.parse(payload)
    assert set(p["series"]) == {"demand", "chiren_withdrawal"}
    d = p.set_index("series")["gwh"]
    assert np.isclose(d["demand"], 122.0) and np.isclose(d["chiren_withdrawal"], 43.0)
    assert E.parse({"operationalData": []}).empty and list(E.parse({}).columns) == E.COLUMNS


def test_features_use_gas_day_d_minus_3_only():
    days = pd.date_range("2026-11-01", "2026-11-20", freq="D")
    daily = pd.DataFrame({"demand": np.arange(len(days), dtype=float) * 10, "chiren_withdrawal": 40.0,
                          "chiren_injection": 5.0}, index=days)
    dd = pd.Series(pd.to_datetime(["2026-11-15", "2026-11-23", "2026-11-24"]), index=[10, 11, 12])
    f = E.features(daily, dd)
    assert list(f.index) == [10, 11, 12]
    assert f.loc[10, "gas_demand"] == daily.loc["2026-11-12", "demand"]                # D-3
    assert f.loc[11, "gas_demand"] == daily.loc["2026-11-20", "demand"]                # newest gas day serves D+3
    assert np.isnan(f.loc[12, "gas_demand"])                                           # never filled from later days
    assert np.isclose(f.loc[10, "gas_demand_anom"], 110 - np.mean([50, 60, 70, 80, 90, 100, 110]))
    assert np.isclose(f.loc[10, "gas_storage_net"], 35.0)


def test_features_do_not_change_when_later_gas_days_arrive():
    days = pd.date_range("2026-11-01", "2026-11-30", freq="D")
    daily = pd.DataFrame({"demand": np.random.default_rng(0).normal(100, 10, len(days)), "chiren_withdrawal": 1.0,
                          "chiren_injection": 0.0}, index=days)
    dd = pd.Series(pd.to_datetime(["2026-11-20"]))
    early = E.features(daily.loc[:"2026-11-17"], dd)                                   # what was known before gate closure
    late = E.features(daily, dd)
    pd.testing.assert_frame_equal(early, late)


def test_vintage_log_keeps_only_new_or_revised_values():
    t0, t1 = pd.Timestamp("2026-12-02 10:00", tz="UTC"), pd.Timestamp("2026-12-03 10:00", tz="UTC")
    a = pd.DataFrame({"gas_day": pd.to_datetime(["2026-12-01", "2026-12-01"]), "series": ["demand", "chiren_withdrawal"],
                      "gwh": [120.0, 43.0], "last_update_utc": pd.to_datetime(["2026-12-02 09:20"] * 2, utc=True),
                      "flow_status": "Confirmed"})
    first = E.vintage_changes(a, None, t0)
    assert len(first) == 2 and (first["fetched_at_utc"] == t0).all()
    b = a.copy()
    b.loc[0, ["gwh", "last_update_utc"]] = [122.0, pd.Timestamp("2026-12-03 11:20", tz="UTC")]
    second = E.vintage_changes(b, first, t1)
    assert list(second["series"]) == ["demand"] and second["gwh"].iloc[0] == 122.0
    assert E.vintage_changes(b, pd.concat([first, second]), t1).empty


def test_gas_rule_passes_by_either_route_only():
    from src.experiments.gas_experiment import passes
    cv = lambda base, gas: pd.DataFrame([base, gas], index=["base", "gas"], columns=["mae", "mae_dm_p", "surge_mae", "surge_dm_p"])
    assert passes(cv([21.0, np.nan, 80.0, np.nan], [20.85, 0.01, 80.0, 0.9])) == dict(point_rule=True, surge_rule=False, passed=True)
    assert passes(cv([21.0, np.nan, 80.0, np.nan], [21.08, 0.30, 77.5, 0.02])) == dict(point_rule=False, surge_rule=True, passed=True)
    assert not passes(cv([21.0, np.nan, 80.0, np.nan], [21.15, 0.30, 70.0, 0.001]))["passed"]      # overall guard broken
    assert not passes(cv([21.0, np.nan, 80.0, np.nan], [20.80, 0.08, 79.0, 0.01]))["passed"]       # not significant overall
