"""Does a band built from the ensemble's own disagreement hold 80 % better than the quantile band?

Every variant runs through the same adaptive conformal update (ACI, gamma 0.05, 180-day window, as in production) over the
walk-forward CV months, the inspected Aug-Oct 2026 holdout, and the live days that have every input logged.

Variants (centre c = (q10 + q90) / 2 of the quantile-LightGBM band; spread s = standard deviation of the four ensemble members):
    production       quantile band, widened to contain the ensemble forecast, absolute conformal scores (what runs now)
    centred          the quantile band's shape moved onto the ensemble forecast: ens - (c - q10) .. ens + (q90 - c)
    spread           ens -/+ k * (s + S0): the width comes only from member disagreement (scores divided by s + S0)
    production/spread    production band, conformal scores divided by (s + S0): wider when the members disagree
    centred/spread   centred band, scores divided by (s + S0)

S0 = 5 EUR/MWh keeps the scale away from zero on days the members agree; it was fixed before any result was seen.

Decision rule, written before the first run (CV months only; holdout and live are reported, never used to choose):
    a variant replaces production only if its CV coverage is within 1 point of 80 %, its worst 30-day CV coverage is at
    least 1 point better than production's, and its average CV width is at most 5 % wider. Among those, the best worst
    30-day coverage wins.

It also writes the production band's coverage by hour, weekday and season (reports/band_coverage_breakdown.csv): an "80 %"
band should hold about 80 % in every slice, not only on average.

Usage: python -m src.experiments.band_experiment   (writes reports/band_experiment.csv, band_experiment_choice.json, band_coverage_breakdown.csv)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C
from src.calibrate import ACI_WINDOW, aci_offsets, worst_rolling_coverage

ACI_GAMMA = 0.05           # production when this experiment ran (pinned, so the table can be reproduced)

log = logging.getLogger("band_experiment")

MEMBERS_CV = {"lgbm_weekly": "lightgbm", "ridge_weekly": "ridge", "level_weekly": "level", "lear_weekly": "lear"}
S0 = 5.0
TARGET, TOL_COVER, MIN_WORST_GAIN, MAX_WIDTH_RATIO = 0.80, 0.01, 0.01, 1.05
PRODUCTION = "production"


def _history() -> pd.DataFrame:
    """CV + holdout hours: actual, ensemble forecast, raw quantiles and the four members, one row per hour."""
    a = pd.read_csv(C.REPORTS / "phase1_predictions.csv", parse_dates=["timestamp_utc", "delivery_day"])
    b = pd.read_csv(C.REPORTS / "predictions.csv", parse_dates=["timestamp_utc"])[["timestamp_utc", "q10", "q90"]]
    d = a.merge(b, on="timestamp_utc", how="inner").rename(columns={"ada4": "ens", **MEMBERS_CV})
    return d[["timestamp_utc", "delivery_day", "split", "actual", "ens", "q10", "q90", *MEMBERS_CV.values()]]


def _live() -> pd.DataFrame:
    """Live hours where the ensemble forecast, the raw band and all four members were logged before the auction."""
    try:
        f = pd.read_csv(C.REPORTS / "forecast_log.csv", parse_dates=["timestamp_utc"])
        f = f[f["is_live"].astype(str).str.lower() == "true"][["timestamp_utc", "delivery_day", "forecast_eur_mwh"]]
        bl = pd.read_csv(C.REPORTS / "band_log.csv", parse_dates=["timestamp_utc"]).rename(columns={"p10_raw": "q10", "p90_raw": "q90"})
        m = pd.read_csv(C.REPORTS / "member_log.csv", parse_dates=["timestamp_utc"])
        m = m[m["source"] == "live"].drop(columns=["delivery_day", "source"])
        h = pd.read_parquet(C.REPORTS / "market_hourly.parquet")["price_BG"]
    except (FileNotFoundError, KeyError):
        return pd.DataFrame()
    d = f.merge(bl.drop(columns="delivery_day"), on="timestamp_utc").merge(m, on="timestamp_utc").rename(columns={"forecast_eur_mwh": "ens"})
    d["actual"] = h.reindex(pd.DatetimeIndex(d["timestamp_utc"])).to_numpy()
    d["delivery_day"], d["split"] = pd.to_datetime(d["delivery_day"]), "live"
    full = d.dropna(subset=["actual", "ens", "q10", "q90", *MEMBERS_CV.values()])
    n_hours = full.groupby("delivery_day")["actual"].transform("size")
    return full[n_hours == 24]


def base_bands(d: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{variant: (lower base, upper base, scale)}; the conformal offsets are measured in units of `scale`."""
    ens, q10, q90 = d["ens"].to_numpy(), d["q10"].to_numpy(), d["q90"].to_numpy()
    s = d[list(MEMBERS_CV.values())].std(axis=1, ddof=1).to_numpy() + S0
    one = np.ones(len(d))
    c = (q10 + q90) / 2
    prod_lo, prod_hi = np.minimum(q10, ens), np.maximum(q90, ens)
    cen_lo, cen_hi = ens - (c - q10), ens + (q90 - c)
    return {PRODUCTION: (prod_lo, prod_hi, one), "centred": (cen_lo, cen_hi, one), "spread": (ens, ens, s),
            "production/spread": (prod_lo, prod_hi, s), "centred/spread": (cen_lo, cen_hi, s)}


def run_variant(d: pd.DataFrame, lo: np.ndarray, hi: np.ndarray, scale: np.ndarray) -> pd.DataFrame:
    """ACI on scores divided by `scale`; returns the hours that have a calibrated band, with p10 / p90 in EUR/MWh."""
    z = pd.DataFrame({"delivery_day": d["delivery_day"].to_numpy(), "actual": d["actual"].to_numpy() / scale,
                      "q10": lo / scale, "q90": hi / scale}, index=d.index)
    off, _ = aci_offsets(z, gamma=ACI_GAMMA, window=ACI_WINDOW)
    o = off.reindex(pd.DatetimeIndex(d["delivery_day"]).normalize())
    out = d[["delivery_day", "split", "actual", "ens"]].copy()
    out["p10"] = np.minimum(lo - o["a_lo"].to_numpy() * scale, d["ens"].to_numpy())
    out["p90"] = np.maximum(hi + o["a_hi"].to_numpy() * scale, d["ens"].to_numpy())
    return out.dropna(subset=["p10", "p90"])


def stats(g: pd.DataFrame) -> dict:
    inside = (g["actual"] >= g["p10"]) & (g["actual"] <= g["p90"])
    return dict(n_hours=len(g), n_days=int(g["delivery_day"].nunique()), coverage=float(inside.mean()),
                below=float((g["actual"] < g["p10"]).mean()), above=float((g["actual"] > g["p90"]).mean()),
                width=float((g["p90"] - g["p10"]).mean()),
                worst_30d=worst_rolling_coverage(g.rename(columns={"p10": "lo", "p90": "hi"}), "lo", "hi"))


SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def breakdown(r: pd.DataFrame, ts: pd.Series) -> pd.DataFrame:
    """Coverage of one variant by local hour, weekday and season, per split."""
    t = pd.DatetimeIndex(pd.to_datetime(ts.loc[r.index], utc=True)).tz_convert(C.LOCAL_TZ)
    g = r.assign(inside=((r["actual"] >= r["p10"]) & (r["actual"] <= r["p90"])).astype(float), width=r["p90"] - r["p10"],
                 hour=t.hour, weekday=t.day_name(), season=t.month.map(SEASONS))
    rows = []
    for dim in ("hour", "weekday", "season"):
        a = g.groupby(["split", dim]).agg(coverage=("inside", "mean"), width=("width", "mean"), n_hours=("inside", "size")).reset_index()
        rows.append(a.rename(columns={dim: "group"}).assign(dimension=dim, group=lambda x: x["group"].astype(str)))
    return pd.concat(rows, ignore_index=True)[["dimension", "group", "split", "coverage", "width", "n_hours"]]


def choose(table: pd.DataFrame) -> tuple[str, list[str]]:
    cv = table[table["split"] == "cv"].set_index("variant")
    p = cv.loc[PRODUCTION]
    ok = cv[(cv["coverage"].sub(TARGET).abs() <= TOL_COVER) & (cv["worst_30d"] >= p["worst_30d"] + MIN_WORST_GAIN)
            & (cv["width"] <= MAX_WIDTH_RATIO * p["width"])].drop(index=PRODUCTION, errors="ignore")
    return (ok["worst_30d"].idxmax() if len(ok) else PRODUCTION), list(ok.index)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    d = pd.concat([_history(), _live()], ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    rows, common = [], None
    runs = {name: run_variant(d, *b) for name, b in base_bands(d).items()}
    for r in runs.values():                                        # identical hours for every variant
        common = r.index if common is None else common.intersection(r.index)
    for name, r in runs.items():
        r = r.loc[common]
        for split in ("cv", "holdout", "live"):
            g = r[r["split"] == split]
            if len(g):
                rows.append(dict(variant=name, split=split, **stats(g)))
    table = pd.DataFrame(rows)
    table.to_csv(C.REPORTS / "band_experiment.csv", index=False)
    breakdown(runs[PRODUCTION].loc[common], d["timestamp_utc"]).to_csv(C.REPORTS / "band_coverage_breakdown.csv", index=False)
    winner, passing = choose(table)
    choice = dict(band=winner, candidates_passing=passing, scale_floor_eur=S0, gamma=ACI_GAMMA, window_days=ACI_WINDOW,
                  rule="CV coverage within 1 point of 80 %, worst 30-day CV coverage at least 1 point above production, CV width at most "
                       "5 % wider; best worst-30-day coverage wins. Holdout and live are reported only.",
                  live_days=int(table.loc[table["split"] == "live", "n_days"].max()) if (table["split"] == "live").any() else 0)
    (C.REPORTS / "band_experiment_choice.json").write_text(json.dumps(choice, indent=2))
    log.info("\n%s", table.round(3).to_string(index=False))
    log.info("choice: %s (passing: %s)", winner, passing)


if __name__ == "__main__":
    main()
