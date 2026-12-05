"""ENTSOG daily physical gas flows at Bulgaria's points (ADR-0002, item 4). Public API, no key.

Series (Bulgartransgaz, BG-TSO-0001), GWh per gas day (06:00-06:00 CET):
    demand              aggregated exits to Bulgarian consumers (FNC-00207), gas-fired power plants included
    chiren_withdrawal   Chiren storage into the network (UGS-00019, entry)
    chiren_injection    network into Chiren storage (UGS-00019, exit)
    turkstream_in       Strandzha 2 entry from Turkey (ITP-00549)
    serbia_out          Kireevo exit to Serbia (ITP-00529)
    igb_in              Stara Zagora entry from the IGB pipeline (ITP-00276)
    greece_in/out       Kulata / Sidirokastron (ITP-00128)
    macedonia_out       Kyustendil exit to North Macedonia (ITP-00036)
    romania_out         Negru Voda II/III exit to Romania (ITP-00059)

Timing: gas day G is first published about 10:00-12:30 CET on G+1 and revised for several days afterwards. Every fetch is
logged in reports/entsog_vintage.csv with ENTSOG's lastUpdateDateTime and our fetch time (only new or changed values), so
what was known at each gate closure can be reconstructed later. A backtest on the cached (latest) values uses gas day D-3 for
delivery day D (`features`, LAG_DAYS), which was published on D-2, a day before gate closure.

Usage: python -m src.entsog              # refresh the last 14 gas days (daily run)
       python -m src.entsog --backfill   # monthly chunks from the project start
"""
from __future__ import annotations

import argparse
import logging
import time

import pandas as pd
import requests

from src import config as C

log = logging.getLogger("entsog")
URL = "https://transparency.entsog.eu/api/v1/operationalData"
OP = "bg-tso-0001"
SERIES = {"demand": "fnc-00207exit", "chiren_withdrawal": "ugs-00019entry", "chiren_injection": "ugs-00019exit",
          "turkstream_in": "itp-00549entry", "serbia_out": "itp-00529exit", "igb_in": "itp-00276entry",
          "greece_in": "itp-00128entry", "greece_out": "itp-00128exit", "macedonia_out": "itp-00036exit",
          "romania_out": "itp-00059exit"}
KEY_TO_SERIES = {OP + v: k for k, v in SERIES.items()}
RAW = C.DATA_RAW / "entsog"
VINTAGE = C.REPORTS / "entsog_vintage.csv"
LAG_DAYS = 3
COLUMNS = ["gas_day", "series", "gwh", "last_update_utc", "flow_status"]


def parse(payload: dict) -> pd.DataFrame:
    """ENTSOG operationalData JSON -> long frame (gas_day, series, gwh, last_update_utc, flow_status)."""
    rows = payload.get("operationalData") or []
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    r = pd.DataFrame(rows)
    r["series"] = (r["operatorKey"] + r["pointKey"] + r["directionKey"]).str.lower().map(KEY_TO_SERIES)
    r = r[r["series"].notna()].copy()
    r["gas_day"] = pd.to_datetime(r["periodFrom"].str[:10])
    r["gwh"] = pd.to_numeric(r["value"], errors="coerce") / 1e6               # kWh/d -> GWh/d
    r["last_update_utc"] = pd.to_datetime(r["lastUpdateDateTime"], utc=True, errors="coerce")
    r["flow_status"] = r.get("flowStatus", pd.Series("", index=r.index)).fillna("").astype(str)
    r = r.dropna(subset=["gwh"]).sort_values("last_update_utc")
    return r.drop_duplicates(["gas_day", "series"], keep="last")[COLUMNS].reset_index(drop=True)


def wide(long: pd.DataFrame) -> pd.DataFrame:
    """One row per gas day, one column per series (GWh)."""
    if not len(long):
        return pd.DataFrame(columns=list(SERIES))
    w = long.pivot_table(index="gas_day", columns="series", values="gwh", aggfunc="last")
    return w.reindex(columns=list(SERIES)).sort_index()


GAS_FEATURES = ["gas_demand", "gas_demand_anom", "gas_storage_net"]   # what features() returns


def features(daily: pd.DataFrame, delivery_days: pd.Series, lag: int = LAG_DAYS) -> pd.DataFrame:
    """Gas-system features for each delivery day D from gas day D-lag (index aligned with `delivery_days`).

    gas_demand        Bulgarian consumption on D-lag (GWh)
    gas_demand_anom   that value minus the mean of the 7 gas days ending on D-lag (a cold snap or gas-fired generation)
    gas_storage_net   Chiren withdrawal minus injection on D-lag (GWh; > 0 means the system draws on storage)
    """
    d = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D")) if len(daily) else daily
    demand = d.get("demand", pd.Series(dtype=float))
    table = pd.DataFrame({"gas_demand": demand, "gas_demand_anom": demand - demand.rolling(7, min_periods=5).mean(),
                          "gas_storage_net": d.get("chiren_withdrawal", pd.Series(dtype=float))
                          - d.get("chiren_injection", pd.Series(dtype=float))})
    table.index = table.index + pd.Timedelta(days=lag)                      # value of gas day G serves delivery day G+lag
    days = pd.DatetimeIndex(pd.to_datetime(delivery_days))
    out = table.reindex(days)
    out.index = delivery_days.index
    return out


def vintage_changes(new: pd.DataFrame, old: pd.DataFrame | None, fetched_at: pd.Timestamp) -> pd.DataFrame:
    """Rows of `new` that are not yet in the vintage log with the same value and update time."""
    if not len(new):
        return pd.DataFrame(columns=COLUMNS + ["fetched_at_utc"])
    n = new.assign(fetched_at_utc=fetched_at)
    if old is None or not len(old):
        return n
    o = old.sort_values("fetched_at_utc").drop_duplicates(["gas_day", "series"], keep="last")
    m = n.merge(o[["gas_day", "series", "gwh", "last_update_utc"]], on=["gas_day", "series"], how="left", suffixes=("", "_old"))
    changed = m["gwh_old"].isna() | ((m["gwh"] - m["gwh_old"]).abs() > 1e-6) | (m["last_update_utc"] != m["last_update_utc_old"])
    return n[changed.to_numpy()]


def fetch(start: pd.Timestamp, end: pd.Timestamp, retries: int = 5, session: requests.Session | None = None) -> pd.DataFrame:
    """Daily physical flows for gas days start..end (inclusive). The API allows few parallel exports: back off and retry."""
    s = session or requests.Session()
    params = {"pointDirection": ",".join(OP + v for v in SERIES.values()), "indicator": "Physical Flow", "periodType": "day",
              "from": f"{start:%Y-%m-%d}", "to": f"{end:%Y-%m-%d}", "timezone": "CET", "limit": -1}
    for attempt in range(1, retries + 1):
        try:
            r = s.get(URL, params=params, timeout=120)
            if r.status_code == 404 or "No result found" in r.text[:200]:
                return pd.DataFrame(columns=COLUMNS)
            if "Too many exports" in r.text[:200] or r.status_code >= 500:
                raise RuntimeError(r.text[:120])
            r.raise_for_status()
            return parse(r.json())
        except Exception as exc:                                             # rate limit, network, 5xx
            wait = 15 * attempt
            log.warning("ENTSOG %s..%s attempt %d failed: %s (retry in %ds)", start.date(), end.date(), attempt, str(exc)[:100], wait)
            time.sleep(wait)
    raise RuntimeError(f"ENTSOG fetch failed for {start.date()}..{end.date()}")


def _chunk_path(month: pd.Period, partial: bool):
    return RAW / f"BG_flows_{month}{'.partial' if partial else ''}.parquet"


def _save_month(month: pd.Period, long: pd.DataFrame, today: pd.Timestamp) -> None:
    """A month is final once its last gas day is 10 days old (revisions have settled); before that it stays partial."""
    RAW.mkdir(parents=True, exist_ok=True)
    final = month.end_time.normalize() + pd.Timedelta(days=10) < today
    long.to_parquet(_chunk_path(month, not final))
    if final:
        _chunk_path(month, True).unlink(missing_ok=True)


def load() -> pd.DataFrame:
    """All cached gas days, wide (GWh)."""
    files = sorted(RAW.glob("BG_flows_*.parquet"))
    if not files:
        return pd.DataFrame(columns=list(SERIES))
    long = pd.concat([pd.read_parquet(f) for f in files])
    long = long.sort_values("last_update_utc").drop_duplicates(["gas_day", "series"], keep="last")
    return wide(long)


def _log_vintage(long: pd.DataFrame, fetched_at: pd.Timestamp) -> int:
    old = None
    if VINTAGE.exists():
        old = pd.read_csv(VINTAGE, parse_dates=["gas_day"])
        old["last_update_utc"] = pd.to_datetime(old["last_update_utc"], utc=True)
    add = vintage_changes(long, old, fetched_at)
    if len(add):
        add.to_csv(VINTAGE, mode="a", header=not VINTAGE.exists(), index=False)
    return len(add)


def update(days: int = 14) -> pd.DataFrame:
    """Daily run: refetch the last `days` gas days, merge them into the monthly chunks and log new or revised values."""
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert(C.LOCAL_TZ).tz_localize(None).normalize()
    new = fetch(today - pd.Timedelta(days=days), today)
    for month, g in new.groupby(new["gas_day"].dt.to_period("M")):
        paths = [p for p in (_chunk_path(month, False), _chunk_path(month, True)) if p.exists()]
        old = pd.concat([pd.read_parquet(p) for p in paths]) if paths else pd.DataFrame(columns=COLUMNS)
        merged = pd.concat([old, g]).sort_values("last_update_utc").drop_duplicates(["gas_day", "series"], keep="last")
        _save_month(month, merged.reset_index(drop=True), today)
    n = _log_vintage(new, now)
    log.info("ENTSOG: %d values fetched (%s..%s), %d new or revised", len(new), new["gas_day"].min().date() if len(new) else "-",
             new["gas_day"].max().date() if len(new) else "-", n)
    return new


def backfill(start: pd.Timestamp | None = None) -> None:
    """Fetch every month from the project start (minus a month for the lag) that is not cached as final."""
    today = pd.Timestamp.now(tz=C.LOCAL_TZ).tz_localize(None).normalize()
    first = ((start or C.START.tz_localize(None)) - pd.DateOffset(months=1)).to_period("M")
    for month in pd.period_range(first, today.to_period("M"), freq="M"):
        if _chunk_path(month, False).exists():
            continue
        long = fetch(month.start_time, min(month.end_time.normalize(), today))
        _save_month(month, long, today)
        log.info("ENTSOG %s: %d values", month, len(long))
        time.sleep(2)                                                        # be gentle with a public API


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    a = ap.parse_args()
    backfill() if a.backfill else update()
