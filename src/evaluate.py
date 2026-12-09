"""Walk-forward validation, metrics and significance tests."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats

from src import config as C
from src.features import TARGET


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------
def test_months(f: pd.DataFrame) -> tuple[list[pd.Period], list[pd.Period]]:
    """(cv_months, holdout_months). Only complete months with targets are used."""
    days = f.loc[f[TARGET].notna(), "delivery_day"]
    months = pd.PeriodIndex(days, freq="M").unique().sort_values()
    last_day = days.max()
    if (last_day + pd.Timedelta(days=1)).day != 1:  # drop incomplete last month
        months = months[:-1]
    months = [m for m in months if m >= pd.Period(C.FIRST_TEST_MONTH, "M")]
    return months[:-C.HOLDOUT_MONTHS], months[-C.HOLDOUT_MONTHS:]


def walk_forward(f: pd.DataFrame, make_model: Callable, features: list[str],
                 months: list[pd.Period], target: str = TARGET, predict_fn: str = "predict",
                 min_train_days: int = 180) -> pd.Series:
    """Expanding window: train on all delivery days before month m, predict month m."""
    out = []
    dmonth = pd.PeriodIndex(f["delivery_day"], freq="M")
    valid = f[target].notna()
    for m in months:
        train = valid & (dmonth < m)
        test = (dmonth == m) & valid
        if train.sum() < min_train_days * 24 or test.sum() == 0:
            continue
        model = make_model()
        model.fit(f.loc[train, features], f.loc[train, target])
        pred = getattr(model, predict_fn)(f.loc[test, features])
        if pred.ndim == 2:
            pred = pred[:, 1]
        out.append(pd.Series(pred, index=f.index[test]))
    return pd.concat(out) if out else pd.Series(dtype=float)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def mae(y, p) -> float:
    return float(np.nanmean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.nanmean((np.asarray(y) - np.asarray(p)) ** 2)))


def pinball(y, q_pred, q: float) -> float:
    d = np.asarray(y) - np.asarray(q_pred)
    return float(np.nanmean(np.maximum(q * d, (q - 1) * d)))


def pinball_loss(y, q_pred, q: float) -> np.ndarray:
    """Pinball (quantile) loss per observation: q * (y - pred) above the quantile, (1 - q) * (pred - y) below it."""
    d = np.asarray(y, dtype=float) - np.asarray(q_pred, dtype=float)
    return np.maximum(q * d, (q - 1) * d)


def interval_score(y, lo, hi, alpha: float = 0.2) -> np.ndarray:
    """Interval (Winkler) score of a central (1 - alpha) band per observation, in the price unit; lower is better.

    width + (2 / alpha) x how far the price landed outside the band. A proper scoring rule (Gneiting & Raftery 2007): a band
    cannot improve it by being too wide (width costs) or too narrow (misses cost 10 x for the 80 % band). It equals
    (2 / alpha) x (pinball at alpha / 2 of `lo` + pinball at 1 - alpha / 2 of `hi`).
    """
    y, lo, hi = (np.asarray(v, dtype=float) for v in (y, lo, hi))
    return (hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (step-down, monotone) for a family of hypotheses tested together; NaN stays NaN."""
    known = sorted(((k, p) for k, p in pvalues.items() if p is not None and not np.isnan(p)), key=lambda kv: kv[1])
    out: dict[str, float] = {k: float("nan") for k in pvalues}
    run = 0.0
    for i, (name, p) in enumerate(known):
        run = max(run, min(1.0, (len(known) - i) * p))
        out[name] = run
    return out


def diebold_mariano(e_model, e_bench, day, loss: str = "abs", max_lag: int = 7) -> tuple[float, float]:
    """DM test on daily-averaged loss differentials (hours within a day are correlated).

    H0: equal accuracy. Negative statistic -> model better. Returns (stat, p-value two-sided).
    Uses Newey-West HAC variance with `max_lag` days and the Harvey et al. small-sample correction.
    """
    lf = np.abs if loss == "abs" else np.square
    d = pd.Series(lf(np.asarray(e_model)) - lf(np.asarray(e_bench))).groupby(np.asarray(day)).mean().dropna()
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    dc = d - d.mean()
    gamma0 = (dc ** 2).mean()
    var = gamma0
    for k in range(1, max_lag + 1):
        w = 1 - k / (max_lag + 1)
        var += 2 * w * (dc.iloc[k:].values * dc.iloc[:-k].values).mean()
    with np.errstate(divide="ignore", invalid="ignore"):   # zero variance: identical forecasts give nan, a constant gap p = 0
        stat = d.mean() / np.sqrt(var / n)
    h = 1
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(np.abs(stat), df=n - 1)
    return float(stat), float(p)


def summarise(pred: pd.DataFrame, models: list[str], spike_threshold: float | None = None) -> pd.DataFrame:
    """Overall metrics per model + per-fold spread + skill vs best naive + DM test."""
    y = pred["actual"]
    naives = [m for m in models if m.startswith("naive")]
    best_naive = min(naives, key=lambda m: mae(y, pred[m])) if naives else None
    rows = []
    folds = pd.PeriodIndex(pred["delivery_day"], freq="M")
    for m in models:
        fold_mae = pred.groupby(folds).apply(lambda g, m=m: mae(g["actual"], g[m]))
        r = dict(model=m, MAE=mae(y, pred[m]), RMSE=rmse(y, pred[m]),
                 MAE_fold_mean=fold_mae.mean(), MAE_fold_std=fold_mae.std(), n_folds=len(fold_mae))
        if best_naive:
            r["skill_vs_best_naive"] = 1 - r["MAE"] / mae(y, pred[best_naive])
            if m != best_naive:
                s, p = diebold_mariano(y - pred[m], y - pred[best_naive], pred["delivery_day"])
                r["DM_stat"], r["DM_p"] = s, p
                r["significant_5pct"] = bool(p < 0.05 and s < 0)
        if spike_threshold is not None:
            sp = y > spike_threshold
            r["MAE_spike_hours"] = mae(y[sp], pred.loc[sp, m]) if sp.any() else np.nan
            neg = y < 0
            r["MAE_negative_hours"] = mae(y[neg], pred.loc[neg, m]) if neg.any() else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["best_naive"] = best_naive
    return out


def error_by(pred: pd.DataFrame, models: list[str], key: str) -> pd.DataFrame:
    g = pred.groupby(key)
    return pd.DataFrame({m: g.apply(lambda d, m=m: mae(d["actual"], d[m])) for m in models})



def bootstrap_skill(pred: pd.DataFrame, model: str, naive: str, block_days: int = 7, n_boot: int = 2000,
                    seed: int = C.SEED) -> tuple[float, float, float]:
    """Skill = 1 - MAE_model / MAE_naive with a 95 % moving-block bootstrap CI over delivery days.

    Days (not hours) are resampled in blocks of `block_days`, because prices are strongly autocorrelated.
    Returns (skill, ci_low, ci_high).
    """
    d = pred.dropna(subset=["actual", model, naive])
    day = d["delivery_day"].dt.normalize()
    am = (d["actual"] - d[model]).abs().groupby(day).sum()
    an = (d["actual"] - d[naive]).abs().groupby(day).sum()
    am, an = am.to_numpy(), an.to_numpy()
    n = len(am)
    point = 1 - am.sum() / an.sum()
    if n < 2 * block_days:
        return float(point), np.nan, np.nan
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_days))
    starts = rng.integers(0, n - block_days + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_days)[None, None, :]).reshape(n_boot, -1)[:, :n]
    skills = 1 - am[idx].sum(axis=1) / an[idx].sum(axis=1)
    lo, hi = np.quantile(skills, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def walk_forward_blocks(f: pd.DataFrame, make_model: Callable, features: list[str], months: list[pd.Period],
                        refit_days: int = 7, target: str = TARGET, min_train_days: int = 180,
                        window_days: int | None = None) -> pd.Series:
    """Walk-forward with a refit every `refit_days` delivery days (monthly refits go stale inside the month).

    Train on all delivery days strictly before the block (optionally only the last `window_days`), predict the block.
    Only days inside `months` are predicted, so the result is comparable hour for hour with `walk_forward`.
    """
    valid = f[target].notna()
    day = f["delivery_day"]
    in_scope = pd.PeriodIndex(day, freq="M").isin(months) & valid
    days = np.sort(day[in_scope].unique())
    out = []
    for i in range(0, len(days), refit_days):
        block = days[i:i + refit_days]
        train = valid & (day < block[0])
        if window_days is not None:
            train &= day >= block[0] - np.timedelta64(window_days, "D")
        test = in_scope & day.isin(block)
        if train.sum() < min_train_days * 24 or test.sum() == 0:
            continue
        model = make_model()
        model.fit(f.loc[train, features], f.loc[train, target])
        out.append(pd.Series(model.predict(f.loc[test, features]), index=f.index[test]))
    return pd.concat(out) if out else pd.Series(dtype=float)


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
