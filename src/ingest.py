"""Download and cache ENTSO-E and Open-Meteo data.

Every request is cached as Parquet in data/raw/<dataset>/<key>_<YYYY-MM>.parquet,
so re-running never downloads the same chunk twice. All indices are stored in UTC.

Usage:
    python -m src.ingest            # full history START..today
    python -m src.ingest --quick    # last 7 days of BG prices (smoke test)
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from src import config as C

log = logging.getLogger("ingest")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def month_chunks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split [start, end) into calendar-month chunks (local time)."""
    edges = list(pd.date_range(start.normalize(), end, freq="MS", tz=start.tz))
    if not edges or edges[0] != start:
        edges = [start] + edges
    if edges[-1] != end:
        edges.append(end)
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def _to_frame(obj, name: str) -> pd.DataFrame:
    if isinstance(obj, pd.Series):
        obj = obj.to_frame(name)
    if isinstance(obj.columns, pd.MultiIndex):
        obj.columns = ["__".join(str(x) for x in c if str(x)) for c in obj.columns]
    obj.index = pd.DatetimeIndex(obj.index).tz_convert("UTC")
    obj.index.name = "timestamp_utc"
    return obj.astype("float64")


def _to_frame_docs(obj) -> pd.DataFrame:
    """Outage documents: keep text columns, put every timestamp in UTC (index = publication time)."""
    df = obj.copy()
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    df.index.name = "created_doc_time"
    for c in ("start", "end"):
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True)
    return df.astype({c: "string" for c in df.columns if df[c].dtype == object})


def cached(path: Path, fetch: Callable[[], pd.DataFrame | None], retries: int = 4,
           is_complete: bool = True) -> pd.DataFrame | None:
    """Return cached parquet or fetch with retry/backoff and save.

    A chunk that ENTSO-E reports as having no data is stored as an empty frame
    (so it is not re-requested). The current, incomplete month is never cached.
    """
    if path.exists():
        return pd.read_parquet(path)
    from entsoe.exceptions import NoMatchingDataError

    empty_reply = 0       # entsoe-py raises AttributeError('NoneType' ... 'text') when ENTSO-E answers with an empty document
    for attempt in range(1, retries + 1):
        try:
            df = fetch()
            break
        except NoMatchingDataError:
            log.warning("no data: %s", path.name)
            df = pd.DataFrame()
            break
        except Exception as exc:  # network / 5xx / rate limit
            empty_reply += isinstance(exc, AttributeError) and "'text'" in str(exc)
            wait = 5 * attempt
            log.warning("attempt %d failed for %s: %s (retry in %ds)", attempt, path.name, exc, wait)
            time.sleep(wait)
    else:
        if is_complete and empty_reply == retries:
            # a finished month answered empty every time: store it as "no data" so later runs stop re-asking
            log.warning("no data (empty reply on every attempt): %s", path.name)
            df = pd.DataFrame()
        else:
            log.error("giving up: %s", path.name)
            return None
    if is_complete:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        path.with_suffix(".partial.parquet").unlink(missing_ok=True)
    elif df is not None and len(df):
        # incomplete (current) month: stored as *.partial.parquet, refreshed on every run
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path.with_suffix(".partial.parquet"))
    return df


# ---------------------------------------------------------------------------
# ENTSO-E
# ---------------------------------------------------------------------------
def entsoe_client():
    from entsoe import EntsoePandasClient

    load_dotenv(C.ROOT / ".env")
    key = os.getenv("ENTSOE_API_KEY")
    if not key or key == "your_token_here":
        raise RuntimeError("ENTSOE_API_KEY missing - copy .env.example to .env and add your token")
    return EntsoePandasClient(api_key=key, retry_count=3, retry_delay=10)


def entsoe_jobs(client) -> dict[str, Callable]:
    """dataset_key -> function(start, end) returning Series/DataFrame."""
    jobs: dict[str, Callable] = {}
    for z in C.PRICE_ZONES:
        jobs[f"prices/{z}"] = lambda s, e, z=z: client.query_day_ahead_prices(z, start=s, end=e)
    for z in C.REGION_PRICE_ZONES:
        jobs[f"prices/{z}"] = lambda s, e, z=z: client.query_day_ahead_prices(z, start=s, end=e)
    for z in C.REGION_FORECAST_ZONES:
        jobs[f"load_forecast/{z}"] = lambda s, e, z=z: client.query_load_forecast(z, start=s, end=e)
        jobs[f"wind_solar_forecast/{z}"] = lambda s, e, z=z: client.query_wind_and_solar_forecast(z, start=s, end=e)
    bg = C.FOCUS_ZONE
    jobs[f"load/{bg}"] = lambda s, e: client.query_load(bg, start=s, end=e)
    jobs[f"load_forecast/{bg}"] = lambda s, e: client.query_load_forecast(bg, start=s, end=e)
    jobs[f"wind_solar_forecast/{bg}"] = lambda s, e: client.query_wind_and_solar_forecast(bg, start=s, end=e)
    jobs[f"generation/{bg}"] = lambda s, e: client.query_generation(bg, start=s, end=e)
    # weekly reservoir and hydro storage level (MWh), published 3 working days after the week (surge experiment, Step 3b)
    jobs[f"hydro_storage/{bg}"] = lambda s, e: client.query_aggregate_water_reservoirs_and_hydro_storage(bg, start=s, end=e)
    # day-ahead net transfer capacities (published before the auction) on the two SDAC-coupled borders
    for n in ("RO", "GR"):
        jobs[f"ntc/{n}_to_{bg}"] = lambda s, e, n=n: client.query_net_transfer_capacity_dayahead(n, bg, start=s, end=e)
        jobs[f"ntc/{bg}_to_{n}"] = lambda s, e, n=n: client.query_net_transfer_capacity_dayahead(bg, n, start=s, end=e)
    # planned/forced unavailability of generation units (documents with publication time -> usable without leakage)
    jobs[f"unavail_gen/{bg}"] = lambda s, e: client.query_unavailability_of_generation_units(bg, start=s, end=e)
    # balancing: contracted reserve capacity prices and volumes (daily agreements) for FCR / aFRR / mFRR
    for pt, name in (("A52", "fcr"), ("A51", "afrr"), ("A47", "mfrr")):
        jobs[f"reserve_price/{name}"] = lambda s, e, pt=pt: client.query_contracted_reserve_prices(
            bg, process_type=pt, start=s, end=e, type_marketagreement_type="A01")
        jobs[f"reserve_amount/{name}"] = lambda s, e, pt=pt: client.query_contracted_reserve_amount(
            bg, process_type=pt, start=s, end=e, type_marketagreement_type="A01")
    for n in C.FLOW_NEIGHBOURS:
        jobs[f"flows/{n}_to_{bg}"] = lambda s, e, n=n: client.query_crossborder_flows(n, bg, start=s, end=e)
        jobs[f"flows/{bg}_to_{n}"] = lambda s, e, n=n: client.query_crossborder_flows(bg, n, start=s, end=e)
    return jobs


GAP_RECHECK_DAYS = 45      # how long after its end a month with missing price hours keeps being re-fetched


def whole_month(s: pd.Timestamp, e: pd.Timestamp, today: pd.Timestamp) -> bool:
    """Is the chunk [s, e) a whole calendar month that has ended? Only those are cached for good.

    Until December 2026 the test was `e <= today and e - s >= 27 days`, which a chunk from the 1st to *today* also passes on
    the 28th-31st: `run_all --ingest-only` (end = today) then stored the running month as finished, and the forecast step never
    downloaded it again (the live runs of 28-30 November 2026 had no load, wind or solar forecast for D-1 or D).
    """
    return s.day == 1 and s == s.normalize() and e == s + pd.DateOffset(months=1) and e <= today


TRUNCATION_CHECK_DAYS = 40   # how long after its end a stored month is checked for a missing tail
TAIL_CHECKED = ("load_forecast", "wind_solar_forecast", "load/", "generation", "flows", "ntc")


def truncated(df: pd.DataFrame | None, e: pd.Timestamp, slack_days: float = 1.0) -> bool:
    """A stored month whose data stop more than `slack_days` before its end (left behind by the bug in `whole_month`)."""
    if df is None or not len(df) or not isinstance(df.index, pd.DatetimeIndex):
        return False
    return bool(df.index.max() < e.tz_convert("UTC") - pd.Timedelta(days=slack_days, hours=1))


def price_gap_hours(df: pd.DataFrame, s: pd.Timestamp, e: pd.Timestamp) -> int:
    """Hours in [s, e) with no value at all (any resolution; a row of all-NaN counts as missing)."""
    if df is None or not len(df) or not isinstance(df.index, pd.DatetimeIndex):
        return int((e - s) / pd.Timedelta(hours=1))
    idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    have = set(idx[df.notna().any(axis=1).to_numpy()].tz_convert("UTC").floor("h"))
    want = pd.date_range(s.tz_convert("UTC"), e.tz_convert("UTC"), freq="h", inclusive="left")
    return int(sum(t not in have for t in want))


def ingest_entsoe(start: pd.Timestamp, end: pd.Timestamp, only: list[str] | None = None,
                  workers: int = 6) -> None:
    """Download all datasets; datasets run in parallel threads (ENTSO-E limit: 400 req/min)."""
    from concurrent.futures import ThreadPoolExecutor

    client = entsoe_client()
    today = C.default_end()

    def run_dataset(key: str, fn: Callable) -> None:
        for s, e in month_chunks(start, end):
            path = C.DATA_RAW / "entsoe" / f"{key}_{s:%Y-%m}.parquet"
            complete = whole_month(s, e, today)
            if (key.startswith(TAIL_CHECKED) and complete and today - e < pd.Timedelta(days=TRUNCATION_CHECK_DAYS)
                    and path.exists() and truncated(pd.read_parquet(path), e)):
                log.warning("%s stops before the end of its month: fetching it again", path.name)
                path.unlink()
            # a recent month stored with missing price hours is fetched again until it is whole (ENTSO-E sometimes publishes late)
            watch = key.startswith("prices") and today - e < pd.Timedelta(days=GAP_RECHECK_DAYS)
            if watch and path.exists() and price_gap_hours(pd.read_parquet(path), s, e):
                log.warning("%s has missing hours: fetching it again", path.name)
                path.unlink()
            if not path.exists():
                log.info("ENTSO-E %s %s", key, f"{s:%Y-%m}")
            conv = _to_frame_docs if key.startswith("unavail") else (lambda x: _to_frame(x, key.split("/")[0]))
            df = cached(path, lambda conv=conv, s=s, e=e: conv(fn(s, e)), is_complete=complete)
            if watch and complete and path.exists() and df is not None and (gap := price_gap_hours(df, s, e)):
                log.warning("%s still misses %d hours: kept as partial, retried next run", path.name, gap)
                path.replace(path.with_suffix(".partial.parquet"))

    jobs = {k: fn for k, fn in entsoe_jobs(client).items()
            if not only or any(k.startswith(o) for o in only)}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(run_dataset, k, fn) for k, fn in jobs.items()]:
            fut.result()


# ---------------------------------------------------------------------------
# Open-Meteo
# ---------------------------------------------------------------------------
OM_ENDPOINTS = {
    # what actually happened (reanalysis / observations)
    "weather_actual": ("https://archive-api.open-meteo.com/v1/archive", ""),
    # forecast issued the day before (Previous Runs API, lead time 24-47h)
    "weather_fc_d1": ("https://previous-runs-api.open-meteo.com/v1/forecast", "_previous_day1"),
    # stitched short-lead forecasts (fallback proxy for periods without D-1 runs)
    "weather_fc_hist": ("https://historical-forecast-api.open-meteo.com/v1/forecast", ""),
}


def _om_fetch(url: str, suffix: str, lat: float, lon: float, s: str, e: str) -> pd.DataFrame:
    hourly = [v + suffix for v in C.WEATHER_VARS]
    r = requests.get(url, params=dict(latitude=lat, longitude=lon, start_date=s, end_date=e,
                                      hourly=",".join(hourly), timezone="UTC",
                                      wind_speed_unit="ms"), timeout=120)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df.index = pd.to_datetime(df.pop("time"), utc=True)
    df.index.name = "timestamp_utc"
    df.columns = [c.replace(suffix, "") if suffix else c for c in df.columns]
    return df.astype("float64")


def ingest_weather(start: pd.Timestamp, end: pd.Timestamp, datasets: list[str] | None = None) -> None:
    today = C.default_end()
    for ds, (url, suffix) in OM_ENDPOINTS.items():
        if datasets and ds not in datasets:
            continue
        for name, (lat, lon) in C.WEATHER_POINTS.items():
            for s, e in month_chunks(start, end):
                path = C.DATA_RAW / "openmeteo" / ds / f"{name}_{s:%Y-%m}.parquet"
                # archive data lags ~5 days; only cache months that ended a week ago
                complete = e <= today - pd.Timedelta(days=7)
                last = (e - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                if not path.exists():
                    log.info("Open-Meteo %s %s %s", ds, name, f"{s:%Y-%m}")
                cached(path, lambda url=url, suffix=suffix, lat=lat, lon=lon, s=s, last=last: _om_fetch(url, suffix, lat, lon, s.strftime("%Y-%m-%d"), last),
                       is_complete=complete)


# ---------------------------------------------------------------------------
# Fuel and carbon prices: src/ingest_fuels.py (re-exported so `from src.ingest import ingest_fuels` keeps working)
# ---------------------------------------------------------------------------
from src.ingest_fuels import (  # noqa: E402,F401
    FUEL_YAHOO,
    OILPRICE_LATEST_URL,
    OILPRICE_URL,
    PINK_COLUMNS,
    PINK_PAGE,
    UA,
    _get,
    ingest_fuels,
    ingest_ttf_daily,
)


# ---------------------------------------------------------------------------
# loading cached raw data
# ---------------------------------------------------------------------------
def load_raw(dataset_key: str, source: str = "entsoe") -> pd.DataFrame:
    """Concatenate all cached monthly chunks for a dataset key, e.g. 'prices/BG'."""
    folder, _, prefix = dataset_key.rpartition("/")
    files = sorted((C.DATA_RAW / source / folder).glob(f"{prefix}_*.parquet"))
    frames = [pd.read_parquet(f) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="last")]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="smoke test: last 7 days BG prices")
    p.add_argument("--only", nargs="*", help="dataset prefixes, e.g. prices load")
    p.add_argument("--skip-weather", action="store_true")
    p.add_argument("--weather-only", action="store_true")
    p.add_argument("--fuels-only", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    end = C.default_end()
    if a.quick:
        client = entsoe_client()
        s = end - pd.Timedelta(days=7)
        px = client.query_day_ahead_prices(C.FOCUS_ZONE, start=s, end=end)
        print(px.head(), "\nrows:", len(px), "| inferred freq:", px.index.to_series().diff().median())
        return
    if a.fuels_only:
        ingest_fuels(force=True)
        return
    if a.weather_only:
        ingest_weather(C.START, end)
        return
    ingest_entsoe(C.START, end, a.only)
    if not a.skip_weather and not a.only:
        ingest_weather(C.START, end)
    if not a.only:
        ingest_fuels()
    log.info("ingest done")


if __name__ == "__main__":
    main()

