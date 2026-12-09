"""Model Confidence Set (Hansen, Lunde and Nason 2011), on its own so the dashboard can import it with numpy and pandas only
(app/requirements.txt has no holidays or scikit-learn; src/evaluate.py pulls in the feature builder)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.10, n_boot: int = 2000, block: int = 7,
                         seed: int = 0) -> pd.DataFrame:
    """Model Confidence Set (Hansen, Lunde & Nason 2011, T_max statistic) on daily losses, one column per model.

    Starting from all models, the worst one is dropped while the test says the remaining models are not equally good;
    what is left is the set that holds the best model with probability 1 - alpha. Days are resampled in moving blocks of
    `block` days, so a run of similar days is not counted as independent evidence. Rows with a missing loss are dropped.

    Returns one row per model: 'mcs_p' (the MCS p-value; the model is in the set when mcs_p >= alpha) and 'in_set'."""
    L = losses.dropna()
    names = list(L.columns)
    x = L.to_numpy(dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max(n - block + 1, 1), size=(n_boot, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n] % n       # moving-block resamples of days
    boot_means = x[idx].mean(axis=1)                                                       # n_boot x models
    means = x.mean(axis=0)
    alive, pvals, running = list(range(len(names))), {}, 0.0
    while len(alive) > 1:
        a = np.array(alive)
        d = means[a] - means[a].mean()                                    # each model's loss against the set's average
        db = boot_means[:, a] - boot_means[:, a].mean(axis=1, keepdims=True)
        var = ((db - d) ** 2).mean(axis=0)
        var = np.where(var > 0, var, np.inf)                              # identical models carry no evidence
        t = d / np.sqrt(var)
        t_boot = ((db - d) / np.sqrt(var)).max(axis=1)
        p = float((t_boot >= t.max()).mean())
        running = max(running, p)
        if p >= alpha:
            break
        worst = int(a[int(np.argmax(t))])
        pvals[names[worst]] = running
        alive.remove(worst)
    for i in alive:
        pvals[names[i]] = 1.0 if len(alive) == 1 else max(running, pvals.get(names[i], 0.0))
    out = pd.DataFrame({"mcs_p": pd.Series(pvals)}).reindex(names)
    out["in_set"] = out["mcs_p"] >= alpha
    return out
