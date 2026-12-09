"""Shadow forecasts: same live rule as the forecast log, only fully published days scored, decision only at 60 days."""
import numpy as np
import pandas as pd

from src import shadow as S


def _rows(day: str, value: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp(day, tz="Europe/Sofia"), periods=24, freq="h").tz_convert("UTC")
    return pd.DataFrame({"production": value, "lgbm": value, "mix": value, "mix_p": 0.1, "mix_s": value, "gas_lgbm": value,
                         "gas_inputs": True, "shadow_trained_until": "2026-11-30"}, index=idx)


def test_live_rule_and_first_live_forecast_kept(tmp_path):
    path = tmp_path / "shadow_log.csv"
    day = pd.Timestamp("2026-12-06")
    before = pd.Timestamp("2026-12-05 09:00", tz="UTC")          # 10:00 CET, before 12:00 CET gate closure on D-1
    after = pd.Timestamp("2026-12-05 12:30", tz="UTC")
    S.append(_rows("2026-12-06", 100.0), day, before, path)
    S.append(_rows("2026-12-06", 999.0), day, before + pd.Timedelta(hours=1), path)   # a later live re-run does not replace
    log = S.append(_rows("2026-12-06", 555.0), day, after, path)                     # after gate closure: never counts
    assert len(log) == 24 and log["is_live"].all() and (log["production"] == 100.0).all()
    log2 = S.append(_rows("2026-12-07", 50.0), pd.Timestamp("2026-12-07"), pd.Timestamp("2026-12-06 13:00", tz="UTC"), path)
    assert not log2.loc[log2["delivery_day"] == "2026-12-07", "is_live"].any()


def _hourly_frame(days: int, mix_better_on_surges: bool) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for i in range(days):
        day = (pd.Timestamp("2026-12-06") + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        actual = 100 + rng.normal(0, 10, 24)
        if i % 3 == 0:
            actual[18:21] += 300                                   # surge hours on every third day
        prod = actual - rng.normal(0, 8, 24)
        prod[actual > 300] -= 150                                  # production misses surges
        mix = prod.copy()
        if mix_better_on_surges:
            mix[actual > 300] += 120
        rows.append(pd.DataFrame({"delivery_day": day, "actual": actual, "production": prod, "lgbm": prod, "mix": mix,
                                  "gas_lgbm": prod + 0.01, "mix_p": 0.1, "excluded": False}))
    return pd.concat(rows, ignore_index=True)


def test_no_decision_before_sixty_counted_days():
    v = S.verdict(_hourly_frame(30, True))
    assert v["counted_days"] == 30 and not v["final"] and v["mix"]["outcome"] == "collecting"


def test_decision_at_sixty_days_uses_the_registered_rules():
    h = _hourly_frame(75, True)
    v = S.verdict(h)
    assert v["final"] and v["counted_days"] == 60 and v["last_day"] == "2027-02-03"          # first 60 days only
    assert v["mix"]["outcome"] == "adopt" and v["mix"]["surge_mae"] < v["mix"]["surge_mae_ref"] - 2
    assert v["gas_lgbm"]["outcome"] == "stop"                                                 # no better than the member


def test_excluded_days_do_not_count_and_partial_days_are_not_scored():
    h = _hourly_frame(3, False)
    h.loc[h["delivery_day"] == "2026-12-07", "excluded"] = True
    assert S.verdict(h)["counted_days"] == 2
    log = _rows("2026-12-06").reset_index().rename(columns={"index": "timestamp_utc"}).assign(delivery_day="2026-12-06", is_live=True)
    prices = pd.Series(120.0, index=pd.DatetimeIndex(log["timestamp_utc"][:20]))           # four hours not published
    assert S.hourly(log, prices, set()).empty
    full = pd.Series(120.0, index=pd.DatetimeIndex(log["timestamp_utc"]))
    d = S.daily(S.hourly(log, full, set()))
    assert len(d) == 1 and np.isclose(d["mae_production"].iloc[0], 20.0) and not d["excluded"].iloc[0]


def test_holm_registration_can_stop_a_borderline_pass(monkeypatch):
    import src.evaluate as E
    monkeypatch.setattr(E, "diebold_mariano", lambda *a, **k: (-2.0, 0.03))      # every test: p = 0.03
    h = _hourly_frame(60, True)
    assert S.verdict(h)["mix"]["outcome"] == "adopt"                             # December 2026 rule: no correction
    reg = S.Registration("later", "docs/x.md", pairs=S.PAIRS, routes=S.DEC_2026.routes, holm=True)
    v = S.verdict(h, reg)
    assert v["mix"]["outcome"] == "stop" and v["mix"]["holm_p"] == {"surge": 0.09}  # three tests in the family: 3 x 0.03


def test_a_later_candidate_counts_only_its_own_days():
    h = _hourly_frame(20, True)
    h["pool"] = h["production"].where(h["delivery_day"] >= "2026-12-16")      # first logged ten days after the others
    reg = S.Registration("later", "docs/x.md", pairs={"pool": "production"}, routes={"pool": ("point",)}, decision_days=60, holm=True)
    assert S.counted_days(h, reg)[0] == "2026-12-16" and S.verdict(h, reg)["counted_days"] == 10
    assert S.verdict(h)["counted_days"] == 20


def test_blend_limits():
    assert np.allclose(S.blend(np.array([100.0, 100.0]), np.array([300.0, 300.0]), np.array([-1.0, 2.0])), [100.0, 300.0])
