"""Shadow forecasts on live days, pre-registered in docs/experiments/2026-12-shadow-forecasts.md.

Two candidates run next to production every day and never change what is published:
    mix        production ensemble + p * (S - ensemble); S = level-adjusted LightGBM trained on surge-labelled hours,
               p = unweighted LightGBM surge classifier             (compared with the production forecast)
    gas_lgbm   LightGBM with the production features + ENTSOG gas features (gas day D-3)
                                                                     (compared with the production LightGBM member)
Models are trained on the same rows as the production bundle and refit whenever production is (models/shadow_models.joblib).
Forecasts go to reports/shadow_log.csv (live = made before gate closure, first per hour kept); scores to
reports/shadow_scores.csv and reports/shadow_summary.json. The decision is taken once, at the first 60 counted days.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src import config as C
from src.features import TARGET
from src.surge import blend  # noqa: F401  (shadow.blend is part of this module's interface)

log = logging.getLogger("shadow")
MODELS = C.MODELS_DIR / "shadow_models.joblib"
LOG = C.REPORTS / "shadow_log.csv"
SCORES = C.REPORTS / "shadow_scores.csv"
SUMMARY = C.REPORTS / "shadow_summary.json"
GATE_TZ = "Europe/Brussels"
POINT_GAIN = 0.10            # point route: MAE at least EUR 0.10/MWh lower than the reference, DM p < 0.05 (all hours)


@dataclass(frozen=True)
class Registration:
    """One pre-registered shadow test (ADR-0004): its candidates, the rules that can adopt each one, and when it decides.

    routes: "surge" = the ADR-0002 surge rule (surge-hour MAE at least EUR 2 lower, DM p < 0.05 on those hours, overall MAE at
    most EUR 0.10 worse); "point" = MAE at least EUR 0.10 lower with DM p < 0.05 on all hours. A candidate is adopted if any
    of its routes passes. holm=True adjusts every (candidate, route) p-value of the registration together (Holm), as ADR-0004
    requires of registrations made after it; the December 2026 registration predates that and keeps its own rule.
    """
    name: str
    doc: str
    pairs: dict[str, str]                       # shadow -> the production series it is judged against
    routes: dict[str, tuple[str, ...]]
    decision_days: int = 60
    holm: bool = False


DEC_2026 = Registration("shadow-forecasts", "docs/experiments/2026-12-shadow-forecasts.md",
                        pairs={"mix": "production", "gas_lgbm": "lgbm"},
                        routes={"mix": ("surge",), "gas_lgbm": ("point", "surge")}, decision_days=60, holm=False)
# ADR-0004, first registration under it (docs/experiments/2026-12-shadow-adr0004.md); run by src/shadow_adr0004.py, which
# logs to its own file so the December registration's log and models are untouched. band_hs is judged on the band route.
ADR0004_1 = Registration("shadow-adr0004", "docs/experiments/2026-12-shadow-adr0004.md",
                         pairs={"pool3": "lgbm", "band_hs": "production band"},
                         routes={"pool3": ("point", "surge"), "band_hs": ("band",)}, decision_days=60, holm=True)
REGISTRATIONS = [DEC_2026, ADR0004_1]
DECISION_DAYS = DEC_2026.decision_days
PAIRS = DEC_2026.pairs
LOG_COLUMNS = ["timestamp_utc", "delivery_day", "production", "lgbm", "mix", "mix_p", "mix_s", "gas_lgbm",
               "gas_inputs", "shadow_trained_until", "generated_at_utc", "is_live"]


# ------------------------------------------------------------------ models
def train(f: pd.DataFrame, feats: list[str], trained_until: str, params: dict | None) -> dict:
    """Fit the shadow models on the production bundle's rows (delivery days up to `trained_until`)."""
    import lightgbm as lgb

    from src.entsog import GAS_FEATURES as GAS
    from src.models import LGBM_DEFAULT, LevelAdjusted, make_lgbm
    from src.surge import surge_label

    rows = f[TARGET].notna() & (f["delivery_day"] <= pd.Timestamp(trained_until))
    level = f["price_d1_mean"].fillna(f["price_7d_mean"])
    lab, thr = surge_label(f[TARGET], level, rows)
    s_feats = feats + [c for c in ("price_d1_mean", "price_7d_mean") if c not in feats]
    surge_rows = rows & lab
    s = LevelAdjusted(make_lgbm()).fit(f.loc[surge_rows, s_feats], f.loc[surge_rows, TARGET])
    clf_params: dict[str, Any] = {**LGBM_DEFAULT, "n_estimators": 400}
    clf = lgb.LGBMClassifier(objective="binary", **clf_params).fit(f.loc[rows, feats], lab[rows].astype(int))
    gas = make_lgbm(params).fit(f.loc[rows, feats + GAS], f.loc[rows, TARGET])
    log.info("shadow models trained to %s (%d rows, %d surge rows, label +%.1f over D-1 mean)", trained_until, int(rows.sum()),
             int(surge_rows.sum()), thr)
    return {"S": s, "p": clf, "gas_lgbm": gas, "features": feats, "s_features": s_feats, "gas_features": GAS,
            "trained_until": str(trained_until), "label_threshold": thr}


def ensure(f: pd.DataFrame, feats: list[str], trained_until: str) -> dict:
    """The saved shadow models if they match the production bundle's training cut-off, otherwise refit and save."""
    from src import registry
    if MODELS.exists():
        try:
            m = registry.load(MODELS)
            if m.get("trained_until") == str(trained_until) and m.get("features") == feats:
                return m
        except registry.IntegrityError as exc:      # an unrecorded file is never loaded: refit from the data instead
            log.warning("%s", exc)
    p = C.MODELS_DIR / "lgbm_best_params.json"
    m = train(f, feats, trained_until, json.loads(p.read_text()) if p.exists() else None)
    registry.save(m, MODELS, note=f"shadow models, trained until {trained_until}")
    return m


def predict(m: dict, X: pd.DataFrame, production: pd.Series, lgbm: pd.Series) -> pd.DataFrame:
    """X: the delivery day's feature rows, with the gas features joined in."""
    p = m["p"].predict_proba(X[m["features"]])[:, 1]
    s = m["S"].predict(X[m["s_features"]])
    out = pd.DataFrame({"production": production.to_numpy(float), "lgbm": lgbm.to_numpy(float)}, index=X.index)
    out["mix_p"], out["mix_s"] = p, s
    out["mix"] = blend(out["production"].to_numpy(), s, p)
    out["gas_lgbm"] = m["gas_lgbm"].predict(X[m["features"] + m["gas_features"]])
    out["gas_inputs"] = bool(X[m["gas_features"]].notna().all().all())
    out["shadow_trained_until"] = m["trained_until"]
    return out


# ------------------------------------------------------------------ log
def append(rows: pd.DataFrame, day: pd.Timestamp, generated_at: pd.Timestamp, path=None,
           columns: list[str] | None = None) -> pd.DataFrame:
    """Add one day's shadow forecasts; the first live forecast of an hour is never replaced (same rule as forecast_log)."""
    path = path or LOG
    columns = columns or LOG_COLUMNS
    r = rows.copy()
    r.index.name = "timestamp_utc"
    r = r.reset_index()
    r["timestamp_utc"] = pd.to_datetime(r["timestamp_utc"], utc=True)
    r["delivery_day"] = str(pd.Timestamp(day).date())
    from src import clock
    r["generated_at_utc"] = generated_at.tz_convert("UTC")
    r["is_live"] = r["generated_at_utc"] < clock.gate_closure(day)
    r = r[columns]
    if path.exists():
        old = pd.read_csv(path, parse_dates=["timestamp_utc", "generated_at_utc"])
        old["timestamp_utc"] = pd.to_datetime(old["timestamp_utc"], utc=True)
        old["generated_at_utc"] = pd.to_datetime(old["generated_at_utc"], utc=True)
        old["is_live"] = old["is_live"].astype(str).str.lower() == "true"
        r = pd.concat([old, r])
    r = r.sort_values(["timestamp_utc", "is_live", "generated_at_utc"], ascending=[True, False, True])
    r = r.drop_duplicates(subset=["timestamp_utc"], keep="first").sort_values("timestamp_utc")
    r.to_csv(path, index=False)
    return r


# ------------------------------------------------------------------ scores
def hourly(lg: pd.DataFrame, prices: pd.Series, excluded: set[str]) -> pd.DataFrame:
    """Live shadow hours with the published price; days without every hour published are dropped."""
    d = lg[lg["is_live"].astype(str).str.lower() == "true"].copy()
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True)
    d["actual"] = prices.reindex(d["timestamp_utc"]).to_numpy()
    d["delivery_day"] = d["delivery_day"].astype(str)
    full = d.groupby("delivery_day")["actual"].transform(lambda a: a.notna().all() and len(a) >= 23)
    d = d[full.astype(bool)]
    d["excluded"] = d["delivery_day"].isin(excluded)
    return d


def daily(h: pd.DataFrame) -> pd.DataFrame:
    cols = ["production", "lgbm", "mix", "gas_lgbm"]
    g = h.groupby("delivery_day")
    out = pd.DataFrame({"hours": g.size(), **{f"mae_{c}": g.apply(lambda x, c=c: (x["actual"] - x[c]).abs().mean()) for c in cols},  # type: ignore[call-overload]
                        "avg_price": g["actual"].mean(), "max_mix_p": g["mix_p"].max(), "excluded": g["excluded"].first()})
    return out.reset_index()


def counted_days(h: pd.DataFrame, reg: Registration = DEC_2026) -> list[str]:
    """The registration's counted days, oldest first, at most `decision_days`: not excluded, and every hour carries every
    series the registration compares (a candidate registered later has no forecasts on the days before it started)."""
    cols = sorted(set(reg.pairs) | set(reg.pairs.values()))
    full = h[cols].notna().all(axis=1).groupby(h["delivery_day"]).transform("all")
    return sorted(h.loc[full & ~h["excluded"], "delivery_day"].unique())[:reg.decision_days]


def _p(x: float) -> float | None:
    return None if x is None or np.isnan(x) else round(float(x), 4)


def route_passes(route: str, m: dict, r: dict, p: float) -> bool:
    """One adoption rule: `m` / `r` are surge_metrics of the shadow and its reference, `p` the (possibly Holm-adjusted)
    DM p-value of that route."""
    from src.surge import OVERALL_GUARD, SURGE_GAIN
    if route == "surge":
        return bool(m["surge_mae"] <= r["surge_mae"] - SURGE_GAIN and p < 0.05 and m["mae"] <= r["mae"] + OVERALL_GUARD)
    if route == "point":
        return bool(m["mae"] <= r["mae"] - POINT_GAIN and p < 0.05)
    raise ValueError(f"unknown route {route!r}")


def verdict(h: pd.DataFrame, reg: Registration = DEC_2026) -> dict:
    """The registered decision on the first `decision_days` counted days (also computed on fewer days, as a running view)."""
    from src.evaluate import diebold_mariano, holm
    from src.surge import surge_metrics

    days = counted_days(h, reg)
    g = h[h["delivery_day"].isin(days)]
    res: dict[str, Any] = {"counted_days": len(days), "decision_days": reg.decision_days, "final": len(days) >= reg.decision_days,
           "first_day": days[0] if days else None, "last_day": days[-1] if days else None}
    if not len(g):
        return res
    stats, pvals = {}, {}
    for shadow, ref in reg.pairs.items():
        m = surge_metrics(g["actual"], g[shadow], g[ref], g[ref], g["delivery_day"])
        r = surge_metrics(g["actual"], g[ref], g[ref], g[ref], g["delivery_day"])
        _, p_all = diebold_mariano(g["actual"] - g[shadow], g["actual"] - g[ref], g["delivery_day"])
        stats[shadow] = (m, r, p_all)
        for route in reg.routes[shadow]:
            pvals[f"{shadow}:{route}"] = m["surge_dm_p"] if route == "surge" else p_all
    adj = holm(pvals) if reg.holm else pvals
    for shadow, ref in reg.pairs.items():
        m, r, p_all = stats[shadow]
        passed = any(route_passes(route, m, r, adj[f"{shadow}:{route}"]) for route in reg.routes[shadow])
        res[shadow] = dict(against=ref, mae=round(m["mae"], 3), mae_ref=round(r["mae"], 3), surge_mae=round(m["surge_mae"], 2),
                           surge_mae_ref=round(r["surge_mae"], 2), surge_dm_p=_p(m["surge_dm_p"]), mae_dm_p=_p(p_all),
                           outcome=("adopt" if passed else "stop") if res["final"] else "collecting")
        if reg.holm:
            res[shadow]["holm_p"] = {route: _p(adj[f"{shadow}:{route}"]) for route in reg.routes[shadow]}
    return res


def update() -> dict | None:
    if not LOG.exists():
        return None
    from src.live_battery import _prices, excluded_days

    lg = pd.read_csv(LOG)
    alarm_p, fl_p = C.REPORTS / "live_alarm.json", C.REPORTS / "forecast_log.csv"
    alarm = json.loads(alarm_p.read_text()) if alarm_p.exists() else None
    fl = pd.read_csv(fl_p, usecols=lambda c: c in ("delivery_day", "price_gap_hours")) if fl_p.exists() else pd.DataFrame()
    h = hourly(lg, _prices(), excluded_days(fl, alarm))
    if not len(h):
        SUMMARY.write_text(json.dumps({"counted_days": 0, "decision_days": DECISION_DAYS, "final": False,
                                       "logging_since": str(lg["delivery_day"].min())}, indent=2))
        return None
    daily(h).round(3).to_csv(SCORES, index=False)
    v = verdict(h)
    v["logging_since"] = str(lg["delivery_day"].min())
    SUMMARY.write_text(json.dumps(v, indent=2))
    log.info("shadow: %d counted days of %d", v["counted_days"], DECISION_DAYS)
    return v


def run_daily(f: pd.DataFrame, X: pd.DataFrame, out: pd.DataFrame, bundle: dict, day: pd.Timestamp) -> None:
    """Called by predict_next_day after the production forecast is written. Never changes it."""
    from src import entsog

    feats = bundle["features"]
    m = ensure(f.join(entsog.features(entsog.load(), f["delivery_day"])), feats, bundle["trained_until"])
    Xg = X.join(entsog.features(entsog.load(), f.loc[X.index, "delivery_day"]))
    rows = predict(m, Xg, out["forecast_eur_mwh"], out["forecast_lgbm_eur_mwh"])
    from src import clock
    append(rows, day, clock.now())
    update()
