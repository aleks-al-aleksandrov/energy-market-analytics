"""Band that scales with volatility and reaches surges, pre-registered in docs/experiments/2026-12-band-volatility-tail.md.

Every variant runs through the production adaptive conformal update (ACI, gamma 0.10, 180-day window):
    production   quantile band widened to contain the ensemble forecast, absolute scores
    vol          scores divided by the std of hourly BG prices over the 7 days ending D-1 (floor EUR 10)
    err          scores divided by the ensemble's mean absolute error over the 7 delivery days ending D-1 (floor EUR 10)
    upper        upper edge = max(q90, ensemble, highest member); lower edge as production
    upper+err    both

RULE (identical to src/experiments/band_experiment.py and src/experiments/band_retest.py; CV months only): CV coverage within 1 point of 80 %,
worst 30-day CV coverage at least 1 point above production, CV width at most 5 % wider; best worst-30-day coverage wins.
Reported only: coverage on the most expensive 5 % of hours, the Aug-Oct 2026 holdout, the live days.

Usage: python -m src.experiments.band_tail_experiment   (writes reports/band_tail.csv and reports/band_tail_choice.json)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C
from src.calibrate import ACI_GAMMA, ACI_WINDOW, ALPHA_RANGE, aci_offsets
from src.experiments.band_experiment import MAX_WIDTH_RATIO, MEMBERS_CV, MIN_WORST_GAIN, TARGET, TOL_COVER, _history, stats

log = logging.getLogger("band_tail")
FLOOR = 10.0
VOL_DAYS = 7
MEMBERS = list(MEMBERS_CV.values())
VARIANTS = {"production": (False, None), "vol": (False, "vol"), "err": (False, "err"), "upper": (True, None), "upper+err": (True, "err")}
SPIKE_SHARE = 0.05


def _local_day(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_convert(C.LOCAL_TZ).tz_localize(None).normalize()


def price_vol(days: pd.Series, h: pd.Series, n: int = VOL_DAYS, floor: float = FLOOR) -> np.ndarray:
    """Std of all hourly prices in the n days ending D-1 (prices of D-1 are published on D-2, before gate closure for D)."""
    h = h.dropna()
    g = pd.DataFrame({"x": h.to_numpy(), "x2": h.to_numpy() ** 2, "n": 1.0}, index=_local_day(h.index)).groupby(level=0).sum()
    g = g.asfreq("D", fill_value=0.0)
    r = g.rolling(n, min_periods=1).sum()
    r = r[g["n"].rolling(n, min_periods=1).sum() >= 24 * (n - 2)]               # at least n-2 full days in the window
    std = np.sqrt(np.maximum(r["x2"] / r["n"] - (r["x"] / r["n"]) ** 2, 0.0))
    std.index = std.index + pd.Timedelta(days=1)                                   # the window ending D-1 serves day D
    out = std.reindex(pd.DatetimeIndex(days).normalize()).to_numpy()
    return np.maximum(np.nan_to_num(out, nan=np.nanmedian(std.to_numpy())), floor)


def ens_err(d: pd.DataFrame, n: int = VOL_DAYS, floor: float = FLOOR) -> np.ndarray:
    """Ensemble MAE over the n calendar days ending D-1 (only days with an outcome count; at least 3 of them)."""
    day = pd.DatetimeIndex(d["delivery_day"]).normalize()
    daily = (d["actual"] - d["ens"]).abs().groupby(day).mean().dropna()
    roll = daily.rolling(f"{n}D", min_periods=3).mean()
    roll.index = roll.index + pd.Timedelta(days=1)
    full = roll.reindex(pd.date_range(daily.index.min(), daily.index.max() + pd.Timedelta(days=1), freq="D")).ffill(limit=n)
    out = full.reindex(day).to_numpy()
    return np.maximum(np.nan_to_num(out, nan=np.nanmedian(roll.to_numpy())), floor)


def _prices() -> pd.Series:
    from src.ingest import load_raw
    return load_raw("prices/BG").iloc[:, 0].resample("1h").mean()


def _live(h: pd.Series) -> pd.DataFrame:
    """Live hours with the logged raw band; members from member_log (live rows win, earlier days use back-test rows: disclosed)."""
    from src.experiments.band_retest import _live as live_band
    d = live_band(h)
    if not len(d):
        return d
    m = pd.read_csv(C.REPORTS / "member_log.csv", parse_dates=["timestamp_utc"])
    m["timestamp_utc"] = pd.to_datetime(m["timestamp_utc"], utc=True)
    m = m.sort_values("source").drop_duplicates("timestamp_utc", keep="last")[["timestamp_utc", *MEMBERS]]   # "live" sorts after "backtest"
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True)
    return d.merge(m, on="timestamp_utc", how="left")


def run(d: pd.DataFrame, upper: bool, scale: np.ndarray) -> pd.DataFrame:
    ens = d["ens"].to_numpy()
    lo = np.minimum(d["q10"].to_numpy(), ens)
    hi = np.maximum(d["q90"].to_numpy(), ens)
    if upper:
        hi = np.maximum(hi, np.nan_to_num(d[MEMBERS].max(axis=1).to_numpy(), nan=-np.inf))
    z = pd.DataFrame({"delivery_day": d["delivery_day"].to_numpy(), "actual": d["actual"].to_numpy() / scale,
                      "q10": lo / scale, "q90": hi / scale}, index=d.index)
    off, _ = aci_offsets(z, gamma=ACI_GAMMA, window=ACI_WINDOW, alpha_range=ALPHA_RANGE)
    o = off.reindex(pd.DatetimeIndex(d["delivery_day"]).normalize())
    out = d[["delivery_day", "split", "actual", "ens"]].copy()
    out["p10"] = np.minimum(lo - o["a_lo"].to_numpy() * scale, ens)
    out["p90"] = np.maximum(hi + o["a_hi"].to_numpy() * scale, ens)
    return out.dropna(subset=["p10", "p90"])


def spike_stats(g: pd.DataFrame, share: float = SPIKE_SHARE) -> dict:
    top = g[g["actual"] >= g["actual"].quantile(1 - share)]
    return dict(spike_coverage=float(((top["actual"] >= top["p10"]) & (top["actual"] <= top["p90"])).mean()),
                spike_above=float((top["actual"] > top["p90"]).mean()))


def choose(table: pd.DataFrame) -> tuple[str, list[str]]:
    cv = table[table["split"] == "cv"].set_index("variant")
    p = cv.loc["production"]
    ok = cv[(cv["coverage"].sub(TARGET).abs() <= TOL_COVER) & (cv["worst_30d"] >= p["worst_30d"] + MIN_WORST_GAIN)
            & (cv["width"] <= MAX_WIDTH_RATIO * p["width"])].drop(index="production", errors="ignore")
    return (ok["worst_30d"].idxmax() if len(ok) else "production"), list(ok.index)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    h = _prices()
    hist = _history()
    hist["timestamp_utc"] = pd.to_datetime(hist["timestamp_utc"], utc=True)
    d = pd.concat([hist, _live(h)], ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    scales = {"vol": price_vol(d["delivery_day"], h), "err": ens_err(d), None: np.ones(len(d))}
    runs = {name: run(d, up, scales[sc]) for name, (up, sc) in VARIANTS.items()}
    common = None
    for r in runs.values():
        common = r.index if common is None else common.intersection(r.index)
    rows = []
    for name, r in runs.items():
        r = r.loc[common]
        for split in ("cv", "holdout", "live"):
            g = r[r["split"] == split]
            if len(g):
                rows.append(dict(variant=name, split=split, **stats(g), **spike_stats(g)))
    table = pd.DataFrame(rows)
    table.to_csv(C.REPORTS / "band_tail.csv", index=False)
    winner, passing = choose(table)
    live_days = int(table.loc[table["split"] == "live", "n_days"].max()) if (table["split"] == "live").any() else 0
    (C.REPORTS / "band_tail_choice.json").write_text(json.dumps(dict(
        band=winner, candidates_passing=passing, gamma=ACI_GAMMA, window_days=ACI_WINDOW, floor_eur=FLOOR, vol_days=VOL_DAYS,
        rule="CV coverage within 1 point of 80 %, worst 30-day CV coverage at least 1 point above production, CV width at most "
             "5 % wider; best worst-30-day coverage wins. Holdout, live and spike hours are reported only.",
        preregistration="docs/experiments/2026-12-band-volatility-tail.md", live_days=live_days,
        next_step="production unchanged" if winner == "production" else f"adopt '{winner}' in src/calibrate.py and the daily update"), indent=2))
    print(table.round(3).to_string(index=False))
    print("winner:", winner, "| passing:", passing)


if __name__ == "__main__":
    main()
