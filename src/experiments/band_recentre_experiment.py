"""Band that moves with the ensemble forecast, pre-registered in docs/experiments/2026-12-band-recentre.md.

Every variant runs through the production adaptive conformal update (ACI, gamma 0.10, 180-day window) and contains the
ensemble forecast:
    production   q10 .. q90
    shift_lgbm   q10 .. q90 moved by (ensemble - LightGBM point)      (live: the production LightGBM member)
    shift_q50    q10 .. q90 moved by (ensemble - q50)                  (no live rows: q50 is not logged live)

RULE (identical to band_experiment, band_retest and band_tail_experiment; CV months only): CV coverage within 1 point of
80 %, worst 30-day CV coverage at least 1 point above production, CV width at most 5 % wider; best worst-30-day coverage
wins. Reported only: coverage on the most expensive 5 % of hours, the Aug-Oct 2026 holdout, the live days.

Usage: python -m src.experiments.band_recentre_experiment   (writes reports/band_recentre.csv and reports/band_recentre_choice.json)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C
from src.calibrate import ACI_GAMMA, ACI_WINDOW, ALPHA_RANGE, aci_offsets
from src.experiments.band_experiment import MAX_WIDTH_RATIO, MIN_WORST_GAIN, TARGET, TOL_COVER, stats
from src.experiments.band_tail_experiment import spike_stats

log = logging.getLogger("band_recentre")
VARIANTS = {"production": None, "shift_lgbm": "lgbm", "shift_q50": "q50"}
DOC = "docs/experiments/2026-12-band-recentre.md"


def history() -> pd.DataFrame:
    """CV + holdout hours: actual, ensemble, raw quantiles, q50 and the monthly LightGBM point."""
    a = pd.read_csv(C.REPORTS / "phase1_predictions.csv", parse_dates=["timestamp_utc", "delivery_day"])
    b = pd.read_csv(C.REPORTS / "predictions.csv", parse_dates=["timestamp_utc"])[["timestamp_utc", "q10", "q50", "q90", "lightgbm"]]
    d = a.merge(b, on="timestamp_utc", how="inner").rename(columns={"ada4": "ens", "lightgbm": "lgbm"})
    return d[["timestamp_utc", "delivery_day", "split", "actual", "ens", "q10", "q50", "q90", "lgbm"]]


def live() -> pd.DataFrame:
    """Live hours with the logged raw band and the production LightGBM member (q50 is not logged live)."""
    try:
        f = pd.read_csv(C.REPORTS / "forecast_log.csv", parse_dates=["timestamp_utc"])
        f = f[f["is_live"].astype(str).str.lower() == "true"][["timestamp_utc", "delivery_day", "forecast_eur_mwh"]]
        bl = pd.read_csv(C.REPORTS / "band_log.csv", parse_dates=["timestamp_utc"]).rename(columns={"p10_raw": "q10", "p90_raw": "q90"})
        m = pd.read_csv(C.REPORTS / "member_log.csv", parse_dates=["timestamp_utc"])
        m = m[m["source"] == "live"][["timestamp_utc", "lightgbm"]].rename(columns={"lightgbm": "lgbm"})
        h = pd.read_parquet(C.REPORTS / "market_hourly.parquet")["price_BG"]
    except (FileNotFoundError, KeyError):
        return pd.DataFrame()
    d = (f.merge(bl[["timestamp_utc", "q10", "q90"]], on="timestamp_utc").merge(m, on="timestamp_utc")
         .rename(columns={"forecast_eur_mwh": "ens"}))
    d["actual"] = h.reindex(pd.DatetimeIndex(d["timestamp_utc"])).to_numpy()
    d["delivery_day"], d["split"], d["q50"] = pd.to_datetime(d["delivery_day"]), "live", np.nan
    full = d.dropna(subset=["actual", "ens", "q10", "q90", "lgbm"])
    return full[full.groupby("delivery_day")["actual"].transform("size") == 24]


def shifted(d: pd.DataFrame, centre: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Raw edges moved by (ensemble - centre); production when centre is None."""
    shift = 0.0 if centre is None else (d["ens"] - d[centre]).to_numpy()
    return d["q10"].to_numpy() + shift, d["q90"].to_numpy() + shift


def run(d: pd.DataFrame, centre: str | None) -> pd.DataFrame:
    """Production ACI on the (shifted) band, with both edges widened to contain the ensemble before and after."""
    if centre is not None:
        d = d.dropna(subset=[centre])
    ens = d["ens"].to_numpy()
    q10, q90 = shifted(d, centre)
    lo, hi = np.minimum(q10, ens), np.maximum(q90, ens)
    z = pd.DataFrame({"delivery_day": d["delivery_day"].to_numpy(), "actual": d["actual"].to_numpy(), "q10": lo, "q90": hi},
                     index=d.index)
    off, _ = aci_offsets(z, gamma=ACI_GAMMA, window=ACI_WINDOW, alpha_range=ALPHA_RANGE)
    o = off.reindex(pd.DatetimeIndex(d["delivery_day"]).normalize())
    out = d[["delivery_day", "split", "actual", "ens"]].copy()
    out["p10"] = np.minimum(lo - o["a_lo"].to_numpy(), ens)
    out["p90"] = np.maximum(hi + o["a_hi"].to_numpy(), ens)
    return out.dropna(subset=["p10", "p90"])


def choose(table: pd.DataFrame) -> tuple[str, list[str]]:
    cv = table[table["split"] == "cv"].set_index("variant")
    p = cv.loc["production"]
    ok = cv[(cv["coverage"].sub(TARGET).abs() <= TOL_COVER) & (cv["worst_30d"] >= p["worst_30d"] + MIN_WORST_GAIN)
            & (cv["width"] <= MAX_WIDTH_RATIO * p["width"])].drop(index="production", errors="ignore")
    return (ok["worst_30d"].idxmax() if len(ok) else "production"), list(ok.index)


def table(d: pd.DataFrame) -> pd.DataFrame:
    runs = {name: run(d, centre) for name, centre in VARIANTS.items()}
    rows = []
    for split in ("cv", "holdout", "live"):
        # compare on the hours every variant with rows in this split has
        have = {n: r[r["split"] == split] for n, r in runs.items() if (r["split"] == split).any()}
        if not have:
            continue
        common = None
        for g in have.values():
            common = g.index if common is None else common.intersection(g.index)
        for name, g in have.items():
            g = g.loc[common]
            rows.append(dict(variant=name, split=split, **stats(g), **spike_stats(g)))
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hist = history()
    hist["timestamp_utc"] = pd.to_datetime(hist["timestamp_utc"], utc=True)
    lv = live()
    if len(lv):
        lv["timestamp_utc"] = pd.to_datetime(lv["timestamp_utc"], utc=True)
    d = pd.concat([hist, lv], ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    t = table(d)
    t.to_csv(C.REPORTS / "band_recentre.csv", index=False)
    winner, passing = choose(t)
    live_days = int(t.loc[t["split"] == "live", "n_days"].max()) if (t["split"] == "live").any() else 0
    (C.REPORTS / "band_recentre_choice.json").write_text(json.dumps(dict(
        band=winner, candidates_passing=passing, gamma=ACI_GAMMA, window_days=ACI_WINDOW,
        rule="CV coverage within 1 point of 80 %, worst 30-day CV coverage at least 1 point above production, CV width at most "
             "5 % wider; best worst-30-day coverage wins. Holdout, live and spike hours are reported only.",
        preregistration=DOC, live_days=live_days,
        next_step="production unchanged" if winner == "production" else f"centre the raw band as '{winner}' in src/predict_next_day.py"),
        indent=2) + "\n")
    print(t.round(3).to_string(index=False))
    print("winner:", winner, "| passing:", passing)


if __name__ == "__main__":
    main()
