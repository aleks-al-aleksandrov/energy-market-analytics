"""Conformal recalibration of the 10-90 % quantile band (conformalised quantile regression, per side).

The raw quantile-LightGBM band covers far less than 80 % of outcomes. For every delivery day D we widen
each side by the 90 % quantile of the recent *out-of-sample* misses of that side:

    lower miss = q10 - actual   (positive when the price fell below the band)
    upper miss = actual - q90   (positive when the price rose above the band)

Only forecasts whose delivery day is on or before D-2 are used (outcomes of D-1 are not final when the forecast
for D is made at gate closure). The window length (days) is chosen on the CV months only; the holdout is
reported as is. Usage: python -m src.calibrate   (reads and updates reports/predictions.csv)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src import config as C

log = logging.getLogger("calibrate")
WINDOWS = [30, 60, 90, 180, None]     # days of history; None = expanding
MIN_HISTORY_DAYS = 60
LEVEL = 0.9                           # each side must be exceeded 10 % of the time


def _conformal_quantile(scores: np.ndarray, level: float = LEVEL) -> float:
    n = len(scores)
    k = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(scores, k))


def offsets_by_day(p: pd.DataFrame, window: int | None) -> pd.DataFrame:
    """Per delivery day: (a_lo, a_hi) estimated from days <= D-2 inside the window."""
    d = p.dropna(subset=["actual", "q10", "q90"])
    day = d["delivery_day"].dt.normalize()
    lo, hi = (d["q10"] - d["actual"]).to_numpy(), (d["actual"] - d["q90"]).to_numpy()
    days = np.sort(day.unique())
    rows = []
    for D in days:
        end = D - np.timedelta64(2, "D")
        sel = (day.to_numpy() <= end)
        if window is not None:
            sel &= day.to_numpy() > end - np.timedelta64(window, "D")
        n_days = len(np.unique(day.to_numpy()[sel]))
        if n_days < (MIN_HISTORY_DAYS if window is None else min(MIN_HISTORY_DAYS, int(0.9 * window))):
            continue
        rows.append((D, _conformal_quantile(lo[sel]), _conformal_quantile(hi[sel]), int(sel.sum())))
    return pd.DataFrame(rows, columns=["delivery_day", "a_lo", "a_hi", "n"]).set_index("delivery_day")


def apply(p: pd.DataFrame, off: pd.DataFrame) -> pd.DataFrame:
    out = p.copy()
    o = off.reindex(out["delivery_day"].dt.normalize())
    out["q10_cal"] = out["q10"].to_numpy() - o["a_lo"].to_numpy()
    out["q90_cal"] = out["q90"].to_numpy() + o["a_hi"].to_numpy()
    return out


def coverage(g: pd.DataFrame, lo: str, hi: str) -> dict:
    g = g.dropna(subset=["actual", lo, hi])
    inside = (g["actual"] >= g[lo]) & (g["actual"] <= g[hi])
    return dict(n=len(g), coverage=float(inside.mean()), below=float((g["actual"] < g[lo]).mean()),
                above=float((g["actual"] > g[hi]).mean()), width=float((g[hi] - g[lo]).mean()))


ACI_GAMMA = 0.10                      # step of the adaptive miss-rate target: 0.05 (src/experiments/phase1_experiment.py) until 2 Dec 2026,
                                      # then 0.10 by the pre-set rule in src/experiments/band_retest.py (CV worst 30 days 73.1 % vs 71.0 %)
ACI_WINDOW = 180
TARGET_MISS = 1 - LEVEL               # each side of the band should be exceeded 10 % of the time
ALPHA_RANGE = (0.005, 0.5)


def centre_band(q10: ArrayLike, q90: ArrayLike, forecast: ArrayLike, q50: ArrayLike | None) -> tuple[np.ndarray, np.ndarray]:
    """Move the raw quantile band by (forecast - q50) so it sits around the forecast; unchanged without q50.
    Adopted on CV months in docs/experiments/2026-12-band-recentre.md (`shift_q50`)."""
    if q50 is None:
        return np.asarray(q10, float), np.asarray(q90, float)
    shift = np.asarray(forecast, float) - np.asarray(q50, float)
    return np.asarray(q10, float) + shift, np.asarray(q90, float) + shift


def _aci_step(alpha: float, miss: float, gamma: float = ACI_GAMMA, alpha_range: tuple[float, float] = ALPHA_RANGE) -> float:
    """Adaptive conformal inference update: missing more often than planned lowers alpha, which widens the band."""
    return float(np.clip(alpha + gamma * (TARGET_MISS - miss), *alpha_range))


def aci_offsets(p: pd.DataFrame, gamma: float = ACI_GAMMA, window: int = ACI_WINDOW,
                min_days: int = MIN_HISTORY_DAYS, alpha_range: tuple[float, float] = ALPHA_RANGE) -> tuple[pd.DataFrame, dict]:
    """Adaptive conformal offsets per delivery day, and the state to carry forward.

    For day D the offset of each side is the (1 - alpha) quantile of that side's misses over the previous `window` days
    (up to D-1: day-ahead prices of D-1 are published on D-2, so they are known at gate closure for D). After D is observed,
    alpha moves by gamma * (0.10 - observed miss rate): a band that misses too often widens, one that never misses narrows.
    Returns (offsets indexed by delivery day with a_lo / a_hi, state for the next day).
    """
    d = p.dropna(subset=["actual", "q10", "q90"])
    day = d["delivery_day"].dt.normalize().to_numpy()
    order = np.argsort(day, kind="stable")
    day_s = day[order]
    lo_s = (d["q10"] - d["actual"]).to_numpy()[order]
    hi_s = (d["actual"] - d["q90"]).to_numpy()[order]
    days = np.unique(day_s)
    starts, ends = np.searchsorted(day_s, days, side="left"), np.searchsorted(day_s, days, side="right")
    a_lo = a_hi = TARGET_MISS
    rows = []
    for i, D in enumerate(days):
        w0 = np.searchsorted(days, D - np.timedelta64(window, "D"), side="left")
        if i - w0 < min_days:
            continue
        sl = slice(starts[w0], ends[i - 1])
        o_lo, o_hi = float(np.quantile(lo_s[sl], 1 - a_lo)), float(np.quantile(hi_s[sl], 1 - a_hi))
        rows.append((D, o_lo, o_hi, a_lo, a_hi))
        today = slice(starts[i], ends[i])
        a_lo = _aci_step(a_lo, float(np.mean(lo_s[today] > o_lo)), gamma, alpha_range)
        a_hi = _aci_step(a_hi, float(np.mean(hi_s[today] > o_hi)), gamma, alpha_range)
    off = pd.DataFrame(rows, columns=["delivery_day", "a_lo", "a_hi", "alpha_lo", "alpha_hi"]).set_index("delivery_day")
    state: dict = {}
    if len(days) > min_days:
        w0 = np.searchsorted(days, days[-1] - np.timedelta64(window - 1, "D"), side="left")
        sl = slice(starts[w0], ends[-1])                                     # window ending on the last observed day
        state = dict(method="aci", gamma=gamma, window_days=window, alpha_lo=a_lo, alpha_hi=a_hi, alpha_range=list(alpha_range),
                     a_lo=float(np.quantile(lo_s[sl], 1 - a_lo)), a_hi=float(np.quantile(hi_s[sl], 1 - a_hi)),
                     as_of=str(pd.Timestamp(days[-1]).date()))
        state["_scores"] = pd.DataFrame({"delivery_day": pd.DatetimeIndex(day_s[sl]), "s_lo": lo_s[sl], "s_hi": hi_s[sl]})
    return off, state


def worst_rolling_coverage(g: pd.DataFrame, lo: str, hi: str, days: int = 30) -> float:
    g = g.dropna(subset=["actual", lo, hi])
    inside = ((g["actual"] >= g[lo]) & (g["actual"] <= g[hi])).groupby(g["delivery_day"].dt.normalize()).mean()
    return float(inside.rolling(days, min_periods=days).mean().min()) if len(inside) >= days else float("nan")


# ---------------------------------------------------------------------------------------------- live (daily) update
BAND_LOG, BAND_SCORES = "band_log.csv", "band_scores.csv"


def log_raw_band(out: pd.DataFrame) -> None:
    """Remember the raw 10 / 90 % quantiles of a live forecast (first forecast of an hour wins), for the daily update."""
    path = C.REPORTS / BAND_LOG
    new = pd.DataFrame({"timestamp_utc": pd.to_datetime(out.index, utc=True), "delivery_day": out["delivery_day"].to_numpy(),
                        "p10_raw": out["p10_raw_eur_mwh"].to_numpy(), "p90_raw": out["p90_raw_eur_mwh"].to_numpy()})
    if path.exists():
        old = pd.read_csv(path)
        old["timestamp_utc"] = pd.to_datetime(old["timestamp_utc"], utc=True)
        new = pd.concat([old, new]).drop_duplicates("timestamp_utc", keep="first")
    new.sort_values("timestamp_utc").tail(24 * 400).to_csv(path, index=False)


def update_live(actual: pd.Series) -> dict | None:
    """Advance the adaptive band with every logged live day whose prices are now published. Returns the new state.

    `actual` is the hourly price series (UTC index). Only days after the state's `as_of` are used, in order, and each day
    is scored against the offsets that were in force before it was observed.
    """
    conf, logp, scp = C.REPORTS / "conformal_offsets.json", C.REPORTS / BAND_LOG, C.REPORTS / BAND_SCORES
    if not (conf.exists() and logp.exists() and scp.exists()):
        return None
    st = json.loads(conf.read_text())
    if st.get("method") != "aci":
        return None
    lg = pd.read_csv(logp)
    lg["timestamp_utc"] = pd.to_datetime(lg["timestamp_utc"], utc=True)
    lg["delivery_day"] = lg["delivery_day"].astype(str)
    lg["actual"] = actual.reindex(pd.DatetimeIndex(lg["timestamp_utc"])).to_numpy()
    scores = pd.read_csv(scp, parse_dates=["delivery_day"])
    done = lg.groupby("delivery_day")["actual"].apply(lambda x: x.notna().all())
    new_days = sorted(d for d in done[done].index if d > st["as_of"])
    for D in new_days:
        g = lg[lg["delivery_day"] == D]
        s_lo, s_hi = (g["p10_raw"] - g["actual"]).to_numpy(), (g["actual"] - g["p90_raw"]).to_numpy()
        rng = tuple(st.get("alpha_range", ALPHA_RANGE))
        st["alpha_lo"] = _aci_step(st["alpha_lo"], float(np.mean(s_lo > st["a_lo"])), st["gamma"], rng)
        st["alpha_hi"] = _aci_step(st["alpha_hi"], float(np.mean(s_hi > st["a_hi"])), st["gamma"], rng)
        scores = pd.concat([scores, pd.DataFrame({"delivery_day": pd.Timestamp(D), "s_lo": s_lo, "s_hi": s_hi})])
        scores = scores[scores["delivery_day"] > pd.Timestamp(D) - pd.Timedelta(days=st["window_days"])]
        st["a_lo"] = float(np.quantile(scores["s_lo"], 1 - st["alpha_lo"]))
        st["a_hi"] = float(np.quantile(scores["s_hi"], 1 - st["alpha_hi"]))
        st["as_of"] = D
    if new_days:
        st["live_days_applied"] = int(st.get("live_days_applied", 0)) + len(new_days)
        conf.write_text(json.dumps(st, indent=2))
        scores.to_csv(scp, index=False)
    return st


def centred_history(p: pd.DataFrame) -> pd.DataFrame:
    """CV / holdout band moved by (ensemble - q50), as the daily forecast does (docs/experiments/2026-12-band-recentre.md).
    The ensemble's back-test forecast is `ada4` in phase1_predictions.csv; hours without it keep the models' band."""
    path = C.REPORTS / "phase1_predictions.csv"
    if "q50" not in p.columns or not path.exists():
        return p
    e = pd.read_csv(path, usecols=["timestamp_utc", "ada4"])
    e["timestamp_utc"] = pd.to_datetime(e["timestamp_utc"], utc=True)
    ens = e.set_index("timestamp_utc")["ada4"].reindex(p.index)
    ok = ens.notna() & p["q50"].notna()
    p = p.copy()
    lo, hi = centre_band(p.loc[ok, "q10"], p.loc[ok, "q90"], ens[ok], p.loc[ok, "q50"])
    p.loc[ok, "q10"], p.loc[ok, "q90"] = lo, hi
    log.info("band centred on the ensemble for %d of %d hours", int(ok.sum()), len(p))
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = pd.read_csv(C.REPORTS / "predictions.csv", parse_dates=["timestamp_utc", "delivery_day"])
    p["timestamp_utc"] = pd.to_datetime(p["timestamp_utc"], utc=True)
    p = p.set_index("timestamp_utc")
    raw = p[["q10", "q90"]].copy()
    p = centred_history(p)
    base = p.dropna(subset=["actual", "q10", "q90"])
    offs = {w: offsets_by_day(base, w) for w in WINDOWS}
    first_cal = max(o.index.min() for o in offs.values())        # common evaluation days for a fair comparison
    rows = []
    for w, off in offs.items():
        cal = apply(base, off)
        cal = cal[cal["delivery_day"] >= first_cal]
        name = "expanding" if w is None else f"{w}d"
        for split in ("cv", "holdout"):
            rows.append(dict(variant=f"conformal {name}", split=split, **coverage(cal[cal["split"] == split], "q10_cal", "q90_cal")))
    comp = pd.DataFrame(rows)
    for split in ("cv", "holdout"):
        g = base[(base["split"] == split) & (base["delivery_day"] >= first_cal)]
        comp = pd.concat([comp, pd.DataFrame([dict(variant="raw quantile band", split=split, **coverage(g, "q10", "q90"))])])
    # adaptive conformal inference, evaluated on the same days
    aci_off, aci_state = aci_offsets(base)
    aci_cal = apply(base, aci_off)
    aci_cal = aci_cal[aci_cal["delivery_day"] >= first_cal]
    aci_name = f"adaptive (ACI, gamma {ACI_GAMMA})"
    for split in ("cv", "holdout"):
        comp = pd.concat([comp, pd.DataFrame([dict(variant=aci_name, split=split,
                                                   **coverage(aci_cal[aci_cal["split"] == split], "q10_cal", "q90_cal"))])])
    # window chosen on CV only: coverage closest to 80 %
    cv = comp[(comp.split == "cv") & comp.variant.str.startswith("conformal")].copy()
    cv["gap"] = (cv["coverage"] - 0.8).abs()
    best = str(cv.loc[cv["gap"].idxmin(), "variant"]).replace("conformal ", "")     # type: ignore[index]
    window = None if best == "expanding" else int(best.rstrip("d"))
    log.info("chosen window (CV only): %s", best)
    # RULE (fixed in src/experiments/phase1_experiment.py before looking): the adaptive band replaces the fixed window if its CV coverage
    # is within 1 point of 80 % and its worst 30-day CV coverage is better. The holdout plays no part.
    fixed_cal = apply(base, offs[window])
    fixed_cal = fixed_cal[fixed_cal["delivery_day"] >= first_cal]
    cvf, cva = fixed_cal[fixed_cal["split"] == "cv"], aci_cal[aci_cal["split"] == "cv"]
    worst_fixed, worst_aci = worst_rolling_coverage(cvf, "q10_cal", "q90_cal"), worst_rolling_coverage(cva, "q10_cal", "q90_cal")
    use_aci = bool(aci_state) and abs(coverage(cva, "q10_cal", "q90_cal")["coverage"] - 0.8) <= 0.01 and worst_aci > worst_fixed
    log.info("worst 30-day CV coverage: fixed %.3f, adaptive %.3f -> %s", worst_fixed, worst_aci, "adaptive" if use_aci else "fixed")
    comp["chosen"] = comp["variant"].eq(aci_name if use_aci else f"conformal {best}")
    comp["worst_30d_cv"] = comp["variant"].map({f"conformal {best}": worst_fixed, aci_name: worst_aci})
    comp.to_csv(C.REPORTS / "quantile_conformal.csv", index=False)
    log.info("\n%s", comp.round(3).to_string(index=False))

    off = aci_off if use_aci else offs[window]
    cal = apply(p, off)
    p["q10_cal"], p["q90_cal"] = cal["q10_cal"], cal["q90_cal"]
    p["q10"], p["q90"] = raw["q10"], raw["q90"]           # the file keeps the models' own quantiles
    p.to_csv(C.REPORTS / "predictions.csv", index_label="timestamp_utc")

    # by-hour coverage after calibration (CV + holdout), for the dashboard
    g = p.dropna(subset=["actual", "q10_cal", "q90_cal"]).assign(hour=lambda d: d["hour"])
    g.groupby("hour").apply(lambda d: pd.Series({
        "coverage_raw": ((d.actual >= d.q10) & (d.actual <= d.q90)).mean(),
        "coverage_cal": ((d.actual >= d.q10_cal) & (d.actual <= d.q90_cal)).mean(),
        "width_raw": (d.q90 - d.q10).mean(), "width_cal": (d.q90_cal - d.q10_cal).mean()})).to_csv(
        C.REPORTS / "quantile_conformal_by_hour.csv")

    if use_aci:      # state for the daily forecast, which keeps adapting between retrains (update_live)
        aci_state.pop("_scores").to_csv(C.REPORTS / BAND_SCORES, index=False)
        aci_state["rule"] = "adaptive conformal inference; adopted on CV months (coverage within 1 point of 80 %, better worst 30 days)"
        json.dump(aci_state, open(C.REPORTS / "conformal_offsets.json", "w"), indent=2)
        print(comp.round(3).to_string(index=False))
        return

    # offsets for the next-day forecast: all days up to yesterday-1 are available at run time
    last = base["delivery_day"].dt.normalize().max()
    sel = base["delivery_day"].dt.normalize() <= last
    if window is not None:
        sel &= base["delivery_day"].dt.normalize() > last - pd.Timedelta(days=window)
    b = base[sel]
    json.dump({"window_days": window, "a_lo": _conformal_quantile((b["q10"] - b["actual"]).to_numpy()),
               "a_hi": _conformal_quantile((b["actual"] - b["q90"]).to_numpy()), "as_of": str(last.date()),
               "rule": "90 % conformal quantile of recent one-sided misses; window chosen on CV months only"},
              open(C.REPORTS / "conformal_offsets.json", "w"), indent=2)
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
