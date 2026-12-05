"""Surge-training experiment: label uses training rows only, blend limits, and the three-part registered rule."""
import numpy as np
import pandas as pd

from src.experiments import surge_training_experiment as S


def test_surge_label_threshold_comes_from_training_rows_only():
    y = pd.Series(np.r_[np.arange(100.0), np.full(10, 1000.0)])
    level = pd.Series(np.zeros(110))
    train = pd.Series(np.r_[np.ones(100, bool), np.zeros(10, bool)])
    lab, thr = S.surge_label(y, level, train)
    assert np.isclose(thr, np.quantile(np.arange(100.0), 0.95))          # the 1000s in the test rows do not move it
    assert lab.iloc[100:].all() and lab.iloc[:95].sum() == 0


def test_blend_is_base_at_zero_and_surge_model_at_one():
    base, surge = np.array([100.0, 100.0, 100.0]), np.array([300.0, 300.0, 300.0])
    assert np.allclose(S.blend(base, surge, np.array([0.0, 0.25, 1.0])), [100.0, 150.0, 300.0])
    assert np.allclose(S.blend(base, surge, np.array([-0.1, 1.2, 0.5])), [100.0, 300.0, 200.0])


def _cv(**rows):
    return pd.DataFrame(rows, index=["mae", "surge_mae", "surge_dm_p"]).T


def test_rule_needs_all_three_parts():
    cv = _cv(base=[21.0, 80.0, np.nan],
             rw180=[21.05, 77.0, 0.01],          # passes: surge -3, significant, overall +0.05
             rw365=[21.20, 75.0, 0.01],          # overall guard broken (+0.20)
             rw730=[20.90, 78.5, 0.01],          # surge gain only 1.5
             mix=[21.00, 76.0, 0.20])            # not significant
    passing, winner = S.decide(cv)
    assert passing == ["rw180"] and winner == "rw180"


def test_lowest_surge_error_wins_among_passing():
    cv = _cv(base=[21.0, 80.0, np.nan], rw180=[21.0, 77.0, 0.01], rw365=[21.1, 79.0, 0.3],
             rw730=[21.0, 78.0, 0.04], mix=[21.08, 74.0, 0.001])
    passing, winner = S.decide(cv)
    assert passing == ["rw180", "rw730", "mix"] and winner == "mix"   # rw730: exactly EUR 2 lower counts
    passing, winner = S.decide(_cv(base=[21.0, 80.0, np.nan], rw180=[21.0, 79.0, 0.01], rw365=[21.0, 80.0, 0.5],
                                   rw730=[21.0, 81.0, 0.5], mix=[22.0, 70.0, 0.001]))
    assert passing == [] and winner is None


def test_surge_metrics_scores_the_most_expensive_hours():
    idx = pd.RangeIndex(40)
    actual = pd.Series(np.r_[np.full(38, 100.0), 500.0, 600.0], index=idx)
    pred = pd.Series(np.r_[np.full(38, 100.0), 400.0, 400.0], index=idx)
    naive = pd.Series(np.full(40, 100.0), index=idx)
    day = pd.Series(np.repeat(np.arange(20), 2), index=idx)
    m = S.surge_metrics(actual, pred, naive, pred, day)
    assert m["surge_hours"] == 2 and np.isclose(m["surge_mae"], 150.0) and np.isclose(m["surge_skill"], 1 - 150 / 450)
    assert np.isnan(m["surge_dm_p"])                                    # a variant is not tested against itself


def test_scenario_check_splits_flagged_hours_by_outcome():
    # two CV hours flagged (p >= 10 %): one spiked, one stayed quiet; one unflagged hour is left out
    d = pd.DataFrame({"delivery_day": pd.to_datetime(["2025-01-10"] * 3), "p": [0.5, 0.2, 0.05],
                      "surge_label": [1, 0, 1], "actual": [300.0, 100.0, 250.0],
                      "S": [280.0, 190.0, 0.0], "base": [200.0, 110.0, 0.0]})
    r = S.scenario_check(d).set_index("window").loc[S.CV_NAME]
    assert r.flagged_hours == 2 and r.flagged_surged_hours == 1 and r.surge_rate_flagged == 0.5
    assert r.s_err_surged == 20.0 and r.base_err_surged == 100.0 and r.base_bias_surged == -100.0
    assert r.s_bias_quiet == 90.0 and r.base_err_quiet == 10.0
    assert r.s_within25_surged == 1.0 and r.base_within25_surged == 0.0
