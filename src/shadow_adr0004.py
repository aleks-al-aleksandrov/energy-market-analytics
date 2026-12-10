"""Shadow arm of docs/experiments/2026-12-shadow-adr0004.md (registration `shadow.ADR0004_1`).

Two candidates run next to production every day and never change what is published:
    pool3     the production LightGBM member trained on BG + RO + HU rows (docs/experiments/2026-12-pooled-regional.md),
              refit whenever production is (models/shadow_pool3.joblib)          (compared with the production LightGBM member)
    band_hs   the production adaptive band run separately per side and day part  (compared with the published band)
Forecasts go to reports/shadow_log_adr0004.csv (live = made before gate closure, first per hour kept); scores to
reports/shadow_scores_adr0004.csv and reports/shadow_summary_adr0004.json. One decision, at the first 60 counted days,
with every p-value of the registration Holm-adjusted together. The December 2026 shadow (src/shadow.py) is untouched.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from src import config as C
from src import shadow
from src.dayparts import MISS_TOL, PARTS, TARGET_MISS, day_part
from src.features import TARGET

log = logging.getLogger("shadow_adr0004")
REG = shadow.ADR0004_1
MODELS = C.MODELS_DIR / "shadow_pool3.joblib"
LOG = C.REPORTS / "shadow_log_adr0004.csv"
SCORES = C.REPORTS / "shadow_scores_adr0004.csv"
SUMMARY = C.REPORTS / "shadow_summary_adr0004.json"
ZONES = ["RO", "HU"]
LOG_COLUMNS = ["timestamp_utc", "delivery_day", "lgbm", "pool3", "p10", "p90", "p10_hs", "p90_hs", "pool3_trained_until",
               "generated_at_utc", "is_live"]
COMPARED = ["lgbm", "pool3", "p10", "p90", "p10_hs", "p90_hs"]


# ------------------------------------------------------------------ pool3
def train_pool3(h: pd.DataFrame, feats: list[str], trained_until: str, params: dict | None) -> dict:
    """Fit pool3 on every zone's delivery days up to the production bundle's cut-off (as pooled_walk_forward does)."""
    from src.models import make_lgbm
    from src.pooled import FLAGS, zone_frames

    frames, _ = zone_frames(h, ZONES)
    cols = feats + FLAGS
    X, y = [], []
    for f in frames.values():
        rows = f[TARGET].notna() & (f["delivery_day"] <= pd.Timestamp(trained_until))
        X.append(f.loc[rows, cols])
        y.append(f.loc[rows, TARGET])
    model = make_lgbm(params).fit(pd.concat(X, ignore_index=True), pd.concat(y, ignore_index=True))
    log.info("pool3 trained to %s on %d rows (%d Bulgarian)", trained_until, sum(len(v) for v in y), len(y[0]))
    return {"model": model, "features": feats, "cols": cols, "trained_until": str(trained_until)}


def ensure_pool3(h: pd.DataFrame, feats: list[str], trained_until: str) -> dict:
    """The saved pool3 model if it matches the production bundle's cut-off and features, otherwise refit and save."""
    from src import registry
    if MODELS.exists():
        try:
            m = registry.load(MODELS)
            if m.get("trained_until") == str(trained_until) and m.get("features") == feats:
                return m
        except registry.IntegrityError as exc:      # an unrecorded file is never loaded: refit from the data instead
            log.warning("%s", exc)
    p = C.MODELS_DIR / "lgbm_best_params.json"
    m = train_pool3(h, feats, trained_until, json.loads(p.read_text()) if p.exists() else None)
    registry.save(m, MODELS, note=f"pool3 shadow (ADR-0004), trained until {trained_until}")
    return m


# ------------------------------------------------------------------ band_hs
def band_history(prices: pd.Series) -> pd.DataFrame:
    """Hourly centred raw band with the price: the back-test band (as production's band is seeded at each retrain), then
    the live raw band of band_log.csv where it exists (live wins on overlap). Only hours with a published price."""
    from src.calibrate import BAND_LOG, centred_history
    parts = []
    bt = C.REPORTS / "predictions.csv"
    if bt.exists():
        p = pd.read_csv(bt, parse_dates=["delivery_day"])
        p["timestamp_utc"] = pd.to_datetime(p["timestamp_utc"], utc=True)
        p = centred_history(p.set_index("timestamp_utc"))
        parts.append(p[["delivery_day", "q10", "q90", "actual"]])
    lg_path = C.REPORTS / BAND_LOG
    if lg_path.exists():
        lg = pd.read_csv(lg_path, parse_dates=["delivery_day"])
        lg["timestamp_utc"] = pd.to_datetime(lg["timestamp_utc"], utc=True)
        lg = lg.set_index("timestamp_utc").rename(columns={"p10_raw": "q10", "p90_raw": "q90"})
        lg["actual"] = prices.reindex(lg.index).to_numpy()
        parts.append(lg[["delivery_day", "q10", "q90", "actual"]])
    if not parts:
        return pd.DataFrame(columns=["delivery_day", "q10", "q90", "actual"])
    d = pd.concat(parts)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d.dropna(subset=["actual", "q10", "q90"])


def band_hs_offsets(hist: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Offsets (a_lo, a_hi) per day part for the next delivery day: the adaptive state after the last observed day."""
    from src.calibrate import aci_offsets
    part = day_part(pd.DatetimeIndex(hist.index))
    out = {}
    for name in PARTS:
        _, st = aci_offsets(hist[part == name])
        if st:
            out[name] = (float(st["a_lo"]), float(st["a_hi"]))
    return out


# ------------------------------------------------------------------ daily
def run_daily(h: pd.DataFrame, X: pd.DataFrame, out: pd.DataFrame, bundle: dict, day: pd.Timestamp) -> pd.DataFrame:
    """Called by predict_next_day after the production forecast is written. Never changes it."""
    from src import clock
    feats = bundle["features"]
    m = ensure_pool3(h, feats, bundle["trained_until"])
    Xp = X[feats].assign(zone_RO=0, zone_HU=0)
    offs = band_hs_offsets(band_history(h[TARGET]))
    part = day_part(pd.DatetimeIndex(out.index))
    a_lo = np.array([offs.get(p, (np.nan, np.nan))[0] for p in part])
    a_hi = np.array([offs.get(p, (np.nan, np.nan))[1] for p in part])
    rows = pd.DataFrame({"lgbm": out["forecast_lgbm_eur_mwh"].to_numpy(float), "pool3": m["model"].predict(Xp[m["cols"]]),
                         "p10": out["p10_eur_mwh"].to_numpy(float), "p90": out["p90_eur_mwh"].to_numpy(float),
                         "p10_hs": out["p10_raw_eur_mwh"].to_numpy(float) - a_lo,
                         "p90_hs": out["p90_raw_eur_mwh"].to_numpy(float) + a_hi,
                         "pool3_trained_until": m["trained_until"]}, index=out.index)
    lg = shadow.append(rows, day, clock.now(), path=LOG, columns=LOG_COLUMNS)
    update(lg)
    return rows


# ------------------------------------------------------------------ scores and the decision
def counted_days(h: pd.DataFrame) -> list[str]:
    full = h[COMPARED].notna().all(axis=1).groupby(h["delivery_day"]).transform("all")
    return sorted(h.loc[full & ~h["excluded"], "delivery_day"].unique())[:REG.decision_days]


def _band(g: pd.DataFrame, lo: str, hi: str) -> dict:
    from src.evaluate import interval_score
    y = g["actual"]
    return dict(interval_score=float(interval_score(y, g[lo], g[hi]).mean()), below=float((y < g[lo]).mean()),
                above=float((y > g[hi]).mean()), width=float((g[hi] - g[lo]).mean()))


def verdict(h: pd.DataFrame) -> dict:
    """The registered decision on the first 60 counted days (also computed on fewer days, as a running view)."""
    from src.evaluate import diebold_mariano, holm, interval_score
    from src.surge import surge_metrics

    days = counted_days(h)
    g = h[h["delivery_day"].isin(days)]
    res: dict[str, Any] = {"registration": REG.doc, "counted_days": len(days), "decision_days": REG.decision_days,
                           "final": len(days) >= REG.decision_days, "first_day": days[0] if days else None,
                           "last_day": days[-1] if days else None}
    if not len(g):
        return res
    day = g["delivery_day"]
    m = surge_metrics(g["actual"], g["pool3"], g["lgbm"], g["lgbm"], day)
    r = surge_metrics(g["actual"], g["lgbm"], g["lgbm"], g["lgbm"], day)
    _, p_all = diebold_mariano(g["actual"] - g["pool3"], g["actual"] - g["lgbm"], day)
    _, p_band = diebold_mariano(interval_score(g["actual"], g["p10_hs"], g["p90_hs"]),
                                interval_score(g["actual"], g["p10"], g["p90"]), day)
    adj = holm({"pool3:point": p_all, "pool3:surge": m["surge_dm_p"], "band_hs:band": p_band})
    pool_pass = any(shadow.route_passes(rt, m, r, adj[f"pool3:{rt}"]) for rt in ("point", "surge"))
    b, b_ref = _band(g, "p10_hs", "p90_hs"), _band(g, "p10", "p90")
    sides_ok = abs(b["below"] - TARGET_MISS) <= MISS_TOL and abs(b["above"] - TARGET_MISS) <= MISS_TOL
    band_pass = bool(b["interval_score"] < b_ref["interval_score"] and adj["band_hs:band"] < 0.05 and sides_ok)

    def outcome(passed: bool) -> str:
        return ("adopt" if passed else "stop") if res["final"] else "collecting"

    res["pool3"] = dict(against="lgbm", mae=round(m["mae"], 3), mae_ref=round(r["mae"], 3), surge_mae=round(m["surge_mae"], 2),
                        surge_mae_ref=round(r["surge_mae"], 2), mae_dm_p=shadow._p(p_all), surge_dm_p=shadow._p(m["surge_dm_p"]),
                        holm_p={rt: shadow._p(adj[f"pool3:{rt}"]) for rt in ("point", "surge")}, outcome=outcome(pool_pass))
    res["band_hs"] = dict(against="published band", **{k: round(v, 4) for k, v in b.items()},
                          **{f"{k}_ref": round(v, 4) for k, v in b_ref.items()}, dm_p=shadow._p(p_band),
                          holm_p=shadow._p(adj["band_hs:band"]), sides_within_5_points=bool(sides_ok), outcome=outcome(band_pass))
    return res


def daily(h: pd.DataFrame) -> pd.DataFrame:
    from src.evaluate import interval_score
    h = h.assign(is_prod=interval_score(h["actual"], h["p10"], h["p90"]), is_hs=interval_score(h["actual"], h["p10_hs"], h["p90_hs"]),
                 ae_lgbm=(h["actual"] - h["lgbm"]).abs(), ae_pool3=(h["actual"] - h["pool3"]).abs())
    g = h.groupby("delivery_day")
    return pd.DataFrame({"hours": g.size(), "mae_lgbm": g["ae_lgbm"].mean(), "mae_pool3": g["ae_pool3"].mean(),
                         "interval_score_band": g["is_prod"].mean(), "interval_score_band_hs": g["is_hs"].mean(),
                         "avg_price": g["actual"].mean(), "excluded": g["excluded"].first()}).reset_index()


def update(lg: pd.DataFrame | None = None) -> dict | None:
    if lg is None:
        if not LOG.exists():
            return None
        lg = pd.read_csv(LOG)
    from src.live_battery import _prices, excluded_days

    alarm_p, fl_p = C.REPORTS / "live_alarm.json", C.REPORTS / "forecast_log.csv"
    alarm = json.loads(alarm_p.read_text()) if alarm_p.exists() else None
    fl = pd.read_csv(fl_p, usecols=lambda c: c in ("delivery_day", "price_gap_hours")) if fl_p.exists() else pd.DataFrame()
    h = shadow.hourly(lg, _prices(), excluded_days(fl, alarm))
    since = str(pd.Series(lg["delivery_day"]).astype(str).min())
    if not len(h):
        SUMMARY.write_text(json.dumps({"registration": REG.doc, "counted_days": 0, "decision_days": REG.decision_days,
                                       "final": False, "logging_since": since}, indent=2))
        return None
    daily(h).round(3).to_csv(SCORES, index=False)
    v = verdict(h)
    v["logging_since"] = since
    SUMMARY.write_text(json.dumps(v, indent=2))
    log.info("shadow (ADR-0004): %d counted days of %d", v["counted_days"], REG.decision_days)
    return v
