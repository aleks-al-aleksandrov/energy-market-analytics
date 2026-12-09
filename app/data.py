"""Dashboard data layer (ADR-0003 #11): cached loaders for the published files in reports/, and the production model's
numbers through src/readmodels.py. No layout or styling here (that is app/theme.py).

Every cached loader takes the file's mtime as an argument, so a pipeline re-run invalidates the cache without a restart.
A file with a contract (src/contracts.py) is checked when it is read; a broken contract is logged, not hidden."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:         # the functions below import src/ (read models), whichever page called them first
    sys.path.append(str(ROOT))
REPORTS = ROOT / "reports"
LOCAL_TZ = "Europe/Sofia"
log = logging.getLogger("dashboard.data")


# --- loaders -----------------------------------------------------------------
# Every cached loader takes the file's mtime as an argument, so a pipeline re-run
# invalidates the cache without restarting the dashboard.
def _mtime(name: str) -> float | None:
    p = REPORTS / name
    return p.stat().st_mtime if p.exists() else None


@st.cache_data(show_spinner=False)
def _market(mtime: float, recent_mtime: float | None = None) -> pd.DataFrame:
    df = pd.read_parquet(REPORTS / "market_hourly.parquet")
    df.index = pd.DatetimeIndex(df.index).tz_convert(LOCAL_TZ)
    if recent_mtime is not None:
        # market_hourly is rebuilt at the weekly retrain; market_recent.csv (90 days of zone prices) is rewritten by every daily
        # run, so prices stay current. Only price columns are extended; other series end where the weekly file ends.
        try:
            r = pd.read_csv(REPORTS / "market_recent.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
            r.index = pd.DatetimeIndex(r.index).tz_convert(LOCAL_TZ)
            cols = [c for c in r.columns if c.startswith("price_")]
            df = df.reindex(df.index.union(r.index))
            for c in cols:
                df[c] = r[c].reindex(df.index).combine_first(df[c]) if c in df else r[c].reindex(df.index)
            if "is_negative" in df and "price_BG" in df:
                df["is_negative"] = (df["price_BG"] < 0).astype(float).where(df["price_BG"].notna())
        except Exception:                                  # a damaged daily file must never break the weekly view
            pass
    return df


def load_market() -> pd.DataFrame | None:
    mt = _mtime("market_hourly.parquet")
    return None if mt is None else _market(mt, _mtime("market_recent.csv"))


def prices_through() -> pd.Timestamp | None:
    """Last hour with a published BG price (local time)."""
    m = load_market()
    if m is None or "price_BG" not in m:
        return None
    s = m["price_BG"].dropna()
    return s.index.max() if len(s) else None


def load_ttf() -> pd.Series | None:
    """Daily TTF front-month (EUR/MWh): the weekly fuel file, extended by the daily snapshots the forecast run logs."""
    parts = []
    fd = load_csv("fuels_daily.csv", parse_dates=["date"])
    if fd is not None and "ttf" in fd:
        parts.append(fd.set_index("date")["ttf"].dropna())
    sn = load_csv("ttf_snapshots.csv", parse_dates=["date"])
    if sn is not None and "ttf_front_eur_mwh" in sn:
        parts.append(sn.set_index("date")["ttf_front_eur_mwh"].dropna())
    if not parts:
        return None
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s if len(s) else None


@st.cache_data(show_spinner=False)
def _csv(name: str, mtime: float, kw: tuple) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(REPORTS / name, **dict(kw))
    except (OSError, ValueError, pd.errors.ParserError):     # missing, empty or damaged file: the page shows its empty state
        return None
    try:                                                     # once per file version (this function is cached on mtime)
        from src import contracts
        for problem in contracts.check(name, df):
            log.warning("%s breaks its contract: %s", name, problem)
    except ImportError:
        pass
    return df


def load_csv(name: str, **kw) -> pd.DataFrame | None:
    mt = _mtime(name)
    if mt is None:
        return None
    df = _csv(name, mt, tuple(sorted(kw.items())))
    return None if df is None else df.copy()


@st.cache_data(show_spinner=False)
def _predictions(mtime: float, phase1_mtime: float | None = None) -> pd.DataFrame | None:
    df = _csv("predictions.csv", mtime, ())
    if df is None:
        return None
    df = df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    if phase1_mtime is not None:
        # the production model (adaptive ensemble) was back-tested in src/experiments/phase1_experiment.py on the same hours
        p1 = _csv("phase1_predictions.csv", phase1_mtime, ())
        choice = load_json("phase1_choice.json") or {}
        col = choice.get("point_forecast", "ada4")
        if p1 is not None and col in p1:
            p1 = p1[["timestamp_utc", col]].copy()
            p1["timestamp_utc"] = pd.to_datetime(p1["timestamp_utc"], utc=True)
            df = df.merge(p1.rename(columns={col: "production"}), on="timestamp_utc", how="left")
    df["time_local"] = df["timestamp_utc"].dt.tz_convert(LOCAL_TZ)
    df["delivery_day"] = pd.to_datetime(df["delivery_day"])
    return df.set_index("time_local")


def load_predictions() -> pd.DataFrame | None:
    mt = _mtime("predictions.csv")
    return None if mt is None else _predictions(mt, _mtime("phase1_predictions.csv"))


# --- one source of truth for the production model's numbers -------------------------------------------------------------
def production_backtest() -> dict:
    """Walk-forward numbers of the model in production (src/experiments/phase1_experiment.py): {'cv': {...}, 'holdout': {...}}."""
    pm, choice = load_csv("phase1_metrics.csv"), load_json("phase1_choice.json") or {}
    if pm is None:
        return {}
    g = pm[pm["model"] == choice.get("point_forecast", "ada4")].set_index("split")
    return {sp: dict(mae=float(r["MAE"]), skill=float(r["skill_vs_naive"]), lo=float(r["skill_lo"]), hi=float(r["skill_hi"]), hours=int(r["n"]))
            for sp, r in g.iterrows()}


def live_excluded_days() -> set[str]:
    """Live days left out of every live score: the forecast ran with missing recent prices (src/readmodels.py)."""
    from src import readmodels
    return readmodels.excluded_days(load_csv("forecast_log.csv"), load_json("live_alarm.json"))


def live_day_frame(fl: pd.DataFrame | None, market: pd.DataFrame | None) -> pd.DataFrame | None:
    """Hour by hour, each live forecast (logged before gate closure) next to the price that cleared and yesterday's price.

    Only hours whose actual price is known are kept, so a day appears once it can be scored. Times are in Sofia time.
    """
    if fl is None or market is None or not len(fl) or "price_BG" not in market:
        return None
    f = fl[fl["is_live"].astype(str).str.lower() == "true"].copy()
    if f.empty:
        return None
    f["timestamp_utc"] = pd.to_datetime(f["timestamp_utc"], utc=True)
    f = f.sort_values("generated_at_utc").drop_duplicates("timestamp_utc", keep="first")   # the first live run is the published one
    px = market.assign(timestamp_utc=pd.to_datetime(market["timestamp_utc"], utc=True)).set_index("timestamp_utc")["price_BG"]
    px = px[~px.index.duplicated()].resample("1h").mean()
    out = pd.DataFrame({"delivery_day": f["delivery_day"].astype(str).to_numpy(),
                        "time": f["timestamp_utc"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).to_numpy(),
                        "forecast": f["forecast_eur_mwh"].to_numpy(), "p10": f["p10_eur_mwh"].to_numpy(), "p90": f["p90_eur_mwh"].to_numpy(),
                        "actual": px.reindex(f["timestamp_utc"]).to_numpy(),
                        "naive": px.shift(24, freq="h").reindex(f["timestamp_utc"]).to_numpy()})
    out = out.dropna(subset=["actual"]).sort_values("time").reset_index(drop=True)
    return out if len(out) else None


def live_record() -> dict | None:
    """The production model's live record (forecasts logged before gate closure), hour-weighted, gap days excluded.
    The same function feeds the API (src/readmodels.py), so the two never disagree."""
    from src import readmodels
    return readmodels.live_record(load_csv("live_track_record.csv"), live_excluded_days(), load_csv("forecast_log.csv"))


def live_battery() -> dict | None:
    """Totals of the battery scheduled on each live forecast (src/live_battery.py): the numbers the Battery page shows."""
    from src import live_battery as lb
    d = load_csv("live_battery.csv")
    return lb.summary(d) if d is not None else None




def load_json(name: str) -> dict | None:
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None
