"""Fuel, carbon and gas prices, which ENTSO-E does not publish (split from src/ingest.py, F4).

Their own sources and key (Yahoo Finance, the World Bank Pink Sheet, OilPriceAPI for daily TTF) and their own retrying GET,
so a change here cannot touch the ENTSO-E or weather downloads. src/ingest.py re-exports every public name.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

from src import config as C

log = logging.getLogger("ingest")          # the same logger as the rest of the ingest: one place in the run log


# ---------------------------------------------------------------------------
# Fuel and carbon prices (not available from ENTSO-E)
# ---------------------------------------------------------------------------
# * Brent, carbon ETC proxy (WisdomTree Carbon, tracks EU-allowance futures) and EUR/USD: Yahoo Finance daily closes
# * EU natural gas: World Bank "Pink Sheet" monthly average (daily TTF history is not freely available)
# * TTF front-month: forward-only daily snapshot log, so real daily gas history accumulates from now on
FUEL_YAHOO = {"brent": "BZ=F", "carbon": "CO2.L", "eurusd": "EURUSD=X"}
PINK_PAGE = "https://www.worldbank.org/en/research/commodity-markets"
PINK_COLUMNS = {"Crude oil, Brent": "brent_usd_bbl", "Natural gas, Europe": "gas_eu_usd_mmbtu",
                "Natural gas, US": "gas_us_usd_mmbtu", "Coal, Australian": "coal_aus_usd_mt"}
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, retries: int = 4, **kw) -> requests.Response:
    for attempt in range(1, retries + 1):
        try:
            headers = {**UA, **kw.pop("headers", {})}
            r = requests.get(url, headers=headers, timeout=60, **kw)
            r.raise_for_status()
            return r
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == retries or status in (401, 402, 403):      # a key or plan problem does not fix itself in a minute
                raise
            log.warning("GET %s failed (%s), retry %d", url[:60], str(exc)[:60], attempt)
            time.sleep(5 * attempt)
    raise RuntimeError("unreachable")


def _yahoo_daily(symbol: str, start: str = "2022-09-01") -> pd.Series:
    """Final daily closes indexed by exchange-local trading date (today's partial bar is dropped)."""
    t = lambda x: int(pd.Timestamp(x, tz="UTC").timestamp())
    r = _get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
             params=dict(period1=t(start), period2=int(time.time()) + 2 * 86400, interval="1d"))
    res = r.json()["chart"]["result"][0]
    tz = res["meta"].get("exchangeTimezoneName", "UTC")
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    close = pd.Series(res["indicators"]["quote"][0]["close"], index=ts, name=symbol).dropna()
    close = close[~close.index.duplicated(keep="last")]
    return close[close.index < pd.Timestamp.now(tz="UTC").tz_convert(tz).tz_localize(None).normalize()]


def _fresh(path: Path, hours: float) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < hours * 3600


def ingest_fuels(force: bool = False) -> None:
    d = C.DATA_RAW / "fuels"
    d.mkdir(parents=True, exist_ok=True)
    for name, sym in FUEL_YAHOO.items():
        path = d / f"{name}_daily.parquet"
        if _fresh(path, 12) and not force:
            continue
        try:
            s = _yahoo_daily(sym)
            s.rename(name).to_frame().to_parquet(path)
            log.info("fuels %s (%s): %d days to %s", name, sym, len(s), s.index.max().date())
        except Exception as exc:
            log.error("fuels %s failed: %s (keeping cached copy if any)", name, exc)
    # World Bank Pink Sheet: refreshed weekly; the landing page always links to the latest workbook
    path = d / "pinksheet_monthly.parquet"
    if not _fresh(path, 24 * 7) or force:
        try:
            import io
            import re

            page = _get(PINK_PAGE).text
            url = re.search(r"https://[^\"']+CMO-Historical-Data-Monthly[.]xlsx", page).group(0)
            raw = pd.read_excel(io.BytesIO(_get(url).content), sheet_name="Monthly Prices", header=None)
            updated = str(raw.iloc[3, 0])
            hdr = raw.iloc[4]
            cols = {i: PINK_COLUMNS[str(v).strip()] for i, v in hdr.items() if str(v).strip() in PINK_COLUMNS}
            m = raw.iloc[6:, [0, *cols]].copy()
            m.columns = ["month", *cols.values()]
            m["month"] = pd.to_datetime(m["month"].astype(str).str.replace("M", "-") + "-01", errors="coerce")
            m = m.dropna(subset=["month"]).set_index("month").apply(pd.to_numeric, errors="coerce")
            m.loc["2020-01-01":].to_parquet(path)
            (d / "pinksheet_meta.txt").write_text("\n".join([updated, url]) + "\n")
            log.info("fuels pink sheet: %s, last month %s", updated, m.dropna(how="all").index.max().date())
        except Exception as exc:
            log.error("fuels pink sheet failed: %s (keeping cached copy if any)", exc)
    ingest_ttf_daily(force=force)
    # forward-only TTF front-month snapshot (daily TTF history is not freely downloadable)
    try:
        r = _get("https://query1.finance.yahoo.com/v8/finance/chart/TTF=F", params=dict(range="1d", interval="1d"))
        px = r.json()["chart"]["result"][0]["meta"]["regularMarketPrice"]
        snap = d / "ttf_snapshots.csv"
        today = pd.Timestamp.now(tz="Europe/Brussels").strftime("%Y-%m-%d")
        old = pd.read_csv(snap) if snap.exists() else pd.DataFrame(columns=["date", "ttf_front_eur_mwh"])
        old = old[old["date"] != today]
        pd.concat([old, pd.DataFrame([{"date": today, "ttf_front_eur_mwh": px}])]).sort_values("date").to_csv(snap, index=False)
    except Exception as exc:
        log.warning("TTF snapshot failed: %s", exc)


OILPRICE_URL = "https://api.oilpriceapi.com/v1/prices/past_month"
OILPRICE_LATEST_URL = "https://api.oilpriceapi.com/v1/prices/latest"


def ingest_ttf_daily(force: bool = False) -> None:
    """Daily TTF (EUR/MWh) from OilPriceAPI, merged into a local cache.

    The free tier returns the latest 500 daily averages whatever dates are requested, so every
    refresh is merged with the cached file and the local history keeps growing beyond 500 days.
    The key is read from OILPRICE_API_KEY in .env; without it this step is skipped.
    """

    from dotenv import load_dotenv

    d = C.DATA_RAW / "fuels"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "ttf_daily.parquet"
    if _fresh(path, 12) and not force:
        return
    load_dotenv(C.ROOT / ".env")
    key = os.getenv("OILPRICE_API_KEY")
    if not key:
        log.warning("OILPRICE_API_KEY missing in .env - daily TTF skipped (monthly gas only)")
        return
    try:
        today = pd.Timestamp.now(tz="UTC")
        auth = {"Authorization": f"Token {key}"}
        try:
            r = _get(OILPRICE_URL, headers=auth, params=dict(by_code="DUTCH_TTF_EUR", interval="1d", start_date="2023-01-01",
                                                            end_date=today.strftime("%Y-%m-%d")))
            rows = r.json()["data"]["prices"]
        except requests.HTTPError as exc:
            if getattr(exc.response, "status_code", None) != 402:
                raise
            # December 2026: the free plan no longer serves history ("Historical data requires paid access"), only the
            # latest quote. One quote per run, dated by when it was recorded, keeps the cached series growing; from
            # then on a day's value is its last recorded quote rather than the daily average.
            log.warning("daily TTF history needs a paid plan: adding the latest quote only")
            rows = [_get(OILPRICE_LATEST_URL, headers=auth, params=dict(by_code="DUTCH_TTF_EUR")).json()["data"]]
        new = pd.Series({pd.Timestamp(x["created_at"]).tz_convert("UTC").tz_localize(None).normalize(): float(x["price"])
                         for x in rows if not x.get("synthetic")}, name="ttf_eur_mwh").sort_index()
        new = new[new.index < today.tz_localize(None).normalize()]      # today's average is still incomplete
        old = pd.read_parquet(path).iloc[:, 0] if path.exists() else pd.Series(dtype=float)
        merged = pd.concat([old, new]).rename("ttf_eur_mwh")
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged.to_frame().to_parquet(path)
        log.info("daily TTF: %d days cached (%s .. %s), last %.1f EUR/MWh", len(merged), merged.index.min().date(),
                 merged.index.max().date(), merged.iloc[-1])
    except Exception as exc:
        log.error("daily TTF failed: %s (keeping cached copy if any)", str(exc)[:120])
