"""Experiment harness and walk-forward cache (ADR-0003 #9, #26)."""
import numpy as np
import pandas as pd
import pytest

from src import wfcache
from src.experiments import harness as H


def test_the_registered_studies_pass_the_audit():
    entries = H.load()
    assert {e.name for e in entries} >= {"shadow-forecasts", "spike-calibration", "gas-flows"}
    assert [f for f in H.audit(entries) if f.level == "error"] == []


def test_only_the_shadow_registration_may_decide_on_live_days():
    bad = H.Entry("x", "docs/experiments/2026-12-gas-flows.md", "src/experiments/gas_experiment.py", [], decides_on="holdout")
    assert any("only the CV months" in f.message for f in H.audit_entry(bad))
    ok = H.Entry("shadow-forecasts", "docs/experiments/2026-12-shadow-forecasts.md", "src/shadow.py", [], decides_on="live-shadow")
    assert not [f for f in H.audit_entry(ok) if f.level == "error"]


def test_a_result_older_than_its_registration_is_an_error(monkeypatch):
    times = {"docs/x.md": "2026-12-04T20:00:00+02:00", "reports/x.csv": "2026-12-03T10:00:00+02:00"}
    monkeypatch.setattr(H, "first_commit", lambda p: times.get(p, ""))
    monkeypatch.setattr(H, "last_commit", lambda p: "")
    e = H.Entry("x", "docs/x.md", "src/x.py", ["reports/x.csv"])
    monkeypatch.setattr(H.Path, "exists", lambda self: True)
    assert any("before the registration" in f.message for f in H.audit_entry(e))


def test_register_refuses_a_name_twice(tmp_path):
    reg = tmp_path / "registry.json"
    H.register("one", "docs/experiments/2026-12-gas-flows.md", "src/experiments/gas_experiment.py", [], path=reg)
    with pytest.raises(ValueError):
        H.register("one", "docs/experiments/2026-12-gas-flows.md", "src/experiments/gas_experiment.py", [], path=reg)
    with pytest.raises(FileNotFoundError):
        H.register("two", "docs/experiments/not-written.md", "src/x.py", [], path=reg)


class Counting:
    fits = 0

    def fit(self, X, y):
        Counting.fits += 1
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def _f():
    idx = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=len(idx)), "price_BG": rng.normal(100, 10, len(idx)),
                         "delivery_day": idx.tz_localize(None).normalize()}, index=idx)


def test_the_cache_returns_the_same_forecast_without_refitting(tmp_path):
    f, months = _f(), [pd.Period("2024-11", "M"), pd.Period("2024-12", "M")]
    Counting.fits = 0
    a = wfcache.cached_walk_forward(f, Counting, ["x"], months, name="mean", cache_dir=tmp_path)
    fits = Counting.fits
    b = wfcache.cached_walk_forward(f, Counting, ["x"], months, name="mean", cache_dir=tmp_path)
    assert fits == 2 and Counting.fits == fits
    pd.testing.assert_series_equal(a.rename("prediction"), b, check_freq=False)


def test_changed_data_or_params_is_a_new_key():
    f, months = _f(), [pd.Period("2024-12", "M")]
    k = wfcache.key("m", {"a": 1}, ["x"], months, f)
    g = f.copy()
    g.iloc[5, 0] += 1
    assert wfcache.key("m", {"a": 2}, ["x"], months, f) != k and wfcache.key("m", {"a": 1}, ["x"], months, g) != k
    assert wfcache.key("m", {"a": 1}, ["x"], months, f.copy()) == k
