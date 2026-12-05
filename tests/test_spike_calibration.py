"""Spike calibration: prior correction undoes class weighting, reliability bands, the registered decision rule."""
import numpy as np
import pandas as pd

from src.experiments import spike_calibration as S


def test_prior_correction_recovers_the_true_rate_and_keeps_the_ranking():
    # a balanced model sees a 5 % event as 50/50: odds are inflated by n0/n1 = 19
    ratio = 0.05 / 0.95
    assert np.isclose(S.prior_correct(np.array([0.5]), ratio)[0], 0.05)
    p = np.array([0.1, 0.4, 0.7, 0.95])
    q = S.prior_correct(p, ratio)
    assert np.all(np.diff(q) > 0) and np.all(q < p)
    assert np.allclose(S.prior_correct(p, 1.0), p)


def test_reliability_bands_report_predicted_and_observed_rates():
    p = np.r_[np.full(100, 0.02), np.full(100, 0.4)]
    y = np.r_[np.zeros(98), np.ones(2), np.zeros(60), np.ones(40)]
    r = S.reliability(y, p).set_index("band")
    assert r.loc["0%-5%", "hours"] == 100 and np.isclose(r.loc["0%-5%", "observed_rate"], 0.02)
    assert r.loc["30%-50%", "hours"] == 100 and np.isclose(r.loc["30%-50%", "mean_predicted"], 0.4)
    assert r.loc["50%+", "hours"] == 0


def test_rule_switches_only_on_a_significantly_lower_brier_score():
    cv = pd.DataFrame({"brier": [0.060, 0.040, 0.041], "dm_p": [np.nan, 0.001, 0.0001]}, index=S.CANDIDATES)
    assert S.decide(cv) == "balanced_prior"
    cv.loc["balanced_prior", "dm_p"] = 0.2
    assert S.decide(cv) == "balanced"                          # the best is not significant: no change
    cv = pd.DataFrame({"brier": [0.040, 0.041, 0.042], "dm_p": [np.nan, 0.001, 0.001]}, index=S.CANDIDATES)
    assert S.decide(cv) == "balanced"


def test_scores_brier_is_mean_squared_error():
    s = S.scores(np.array([0, 1, 0, 1]), np.array([0.0, 1.0, 0.5, 0.5]))
    assert np.isclose(s["brier"], 0.125) and s["event_rate"] == 0.5 and np.isclose(s["auc"], 0.875)


def test_one_risk_scale_for_every_page():
    from src import config as C
    assert [C.spike_risk_level(p) for p in (0.0, 0.099, 0.10, 0.29, 0.30, 0.9)] == ["low", "low", "medium", "medium", "high", "high"]


def test_production_spike_model_is_unweighted():
    import inspect

    from src import ml_plus
    assert "balanced=False" in inspect.getsource(ml_plus.fit_spike_model)
