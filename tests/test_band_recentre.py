"""Band recentring study (docs/experiments/2026-12-band-recentre.md): synthetic data only."""
import numpy as np
import pandas as pd

from src.experiments import band_recentre_experiment as B


def _frame():
    return pd.DataFrame({"ens": [400.0, 100.0], "q10": [200.0, 80.0], "q50": [250.0, 100.0], "q90": [300.0, 130.0],
                         "lgbm": [260.0, 90.0]})


def test_shift_moves_the_band_and_keeps_its_width():
    d = _frame()
    lo, hi = B.shifted(d, "lgbm")
    assert list(lo) == [340.0, 90.0] and list(hi) == [440.0, 140.0]
    assert np.allclose(hi - lo, d["q90"] - d["q10"])
    lo0, hi0 = B.shifted(d, None)
    assert list(lo0) == [200.0, 80.0] and list(hi0) == [300.0, 130.0]


def test_choose_needs_coverage_worst_window_and_width():
    t = pd.DataFrame([
        dict(variant="production", split="cv", coverage=0.80, worst_30d=0.60, width=100.0),
        dict(variant="shift_lgbm", split="cv", coverage=0.805, worst_30d=0.62, width=104.0),
        dict(variant="shift_q50", split="cv", coverage=0.80, worst_30d=0.65, width=110.0),     # too wide
    ])
    assert B.choose(t) == ("shift_lgbm", ["shift_lgbm"])


def test_centre_band_is_a_no_op_without_q50():
    from src.calibrate import centre_band
    lo, hi = centre_band([1.0, 2.0], [3.0, 4.0], [10.0, 10.0], None)
    assert list(lo) == [1.0, 2.0] and list(hi) == [3.0, 4.0]
    lo, hi = centre_band([200.0], [300.0], [400.0], [250.0])
    assert list(lo) == [350.0] and list(hi) == [450.0]


def test_retrain_seeds_the_adaptive_band_on_the_centred_history(tmp_path, monkeypatch):
    from src import calibrate
    from src import config as C
    monkeypatch.setattr(C, "REPORTS", tmp_path)
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    pd.DataFrame({"timestamp_utc": idx, "ada4": [400.0, np.nan, 100.0]}).to_csv(tmp_path / "phase1_predictions.csv", index=False)
    p = pd.DataFrame({"q10": [200.0, 50.0, 80.0], "q50": [250.0, 60.0, 100.0], "q90": [300.0, 70.0, 130.0]}, index=idx)
    out = calibrate.centred_history(p)
    assert list(out["q10"]) == [350.0, 50.0, 80.0] and list(out["q90"]) == [450.0, 70.0, 130.0]   # no ensemble -> unchanged
    assert list(p["q10"]) == [200.0, 50.0, 80.0]                                                    # input not modified
    assert calibrate.centred_history(p.drop(columns="q50")) is not None


def test_schema_4_upgrade_adds_a_q50_trained_like_q10():
    import lightgbm  # noqa: F401

    from src import registry
    from src.models import make_lgbm
    rng = np.random.default_rng(1)
    f = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    f["price_eur_mwh"] = 100 + 10 * f["a"] + rng.normal(size=300)
    f["delivery_day"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(300) // 24, unit="D")
    from src.features import TARGET
    f = f.rename(columns={"price_eur_mwh": TARGET})
    q10 = make_lgbm({"n_estimators": 20, "verbose": -1}, objective="quantile", alpha=0.1).fit(f[["a", "b"]], f[TARGET])
    bundle = {"models": {"q10": q10}, "features": ["a", "b"], "trained_until": "2026-01-20"}
    registry._add_q50(bundle, f)
    q50 = bundle["models"]["q50"]
    assert q50.get_params()["alpha"] == 0.5 and len(q50.predict(f[["a", "b"]].head(3))) == 3
    stub = {"models": {"q10": object()}, "features": ["a"], "trained_until": "2026-01-20"}
    registry._add_q50(stub, f)
    assert "q50" not in stub["models"]
