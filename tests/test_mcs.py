"""C7: the Model Confidence Set keeps models that cannot be told apart from the best and drops clearly worse ones."""
import numpy as np
import pandas as pd

from src.evaluate import model_confidence_set


def _losses(n=400, seed=1):
    rng = np.random.default_rng(seed)
    common = rng.gamma(2.0, 10.0, n)                                   # shared day difficulty, as in real errors
    return pd.DataFrame({"best": common + rng.normal(0, 2, n), "twin": common + rng.normal(0.0, 2, n),
                         "worse": common + 6 + rng.normal(0, 2, n), "awful": common + 15 + rng.normal(0, 2, n)})


def test_clearly_worse_models_leave_the_set_and_close_ones_stay():
    r = model_confidence_set(_losses())
    assert r.loc["best", "in_set"] and r.loc["twin", "in_set"]
    assert not r.loc["worse", "in_set"] and not r.loc["awful", "in_set"]
    assert r.loc["awful", "mcs_p"] <= r.loc["worse", "mcs_p"]           # p-values never fall as models are dropped


def test_it_is_reproducible_and_keeps_at_least_one_model():
    a, b = model_confidence_set(_losses()), model_confidence_set(_losses())
    pd.testing.assert_frame_equal(a, b)
    one = model_confidence_set(_losses()[["awful", "best"]])
    assert one["in_set"].sum() == 1 and one.loc["best", "in_set"]
