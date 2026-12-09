"""ENTSO-E canary (A4 a): call every query the pipeline uses on a short recent window and check shape and freshness.

Runs weekly in CI (and on demand), so a change in the ENTSO-E API or in entsoe-py shows up on an idle week instead of
on the morning a forecast depends on it. It writes nothing; it prints one line per query and exits 1 when a query the
live forecast needs fails, 0 otherwise (a research query that fails is reported, not fatal).

    python -m src.canary            # needs ENTSOE_API_KEY (from .env locally, a repository secret in CI)
"""
from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from src import config as C

log = logging.getLogger("canary")

# Queries the live forecast cannot do without: BG and neighbour prices (features, backup), BG load forecast (residual load).
REQUIRED = {f"prices/{z}" for z in C.PRICE_ZONES} | {f"load_forecast/{C.FOCUS_ZONE}"}
# How old the newest value may be, in days, by dataset family (published with a delay, weekly, or only when there is news).
MAX_AGE_DAYS = {"prices": 1, "load_forecast": 1, "wind_solar_forecast": 2, "load": 3, "generation": 5, "flows": 5, "ntc": 3,
                "hydro_storage": 21, "unavail_gen": None, "reserve_price": None, "reserve_amount": None}
WINDOW_DAYS = 10           # long enough for the weekly hydro series' last point to fall inside with the 21-day rule below


@dataclass
class Result:
    key: str
    ok: bool
    rows: int
    newest: pd.Timestamp | None
    note: str

    @property
    def required(self) -> bool:
        return self.key in REQUIRED


def check(key: str, fetch: Callable, start: pd.Timestamp, end: pd.Timestamp, now: pd.Timestamp) -> Result:
    family = key.split("/")[0]
    window = (start - pd.Timedelta(days=21), end) if family == "hydro_storage" else (start, end)
    try:
        df = fetch(*window)
    except Exception as exc:                                  # noqa: BLE001  the canary's job is to report any failure
        name = type(exc).__name__
        if name == "NoMatchingDataError" and MAX_AGE_DAYS.get(family, 1) is None:
            return Result(key, True, 0, None, "no documents in the window (normal for event data)")
        return Result(key, False, 0, None, f"{name}: {str(exc)[:100]}")
    if df is None or len(df) == 0:
        return Result(key, MAX_AGE_DAYS.get(family, 1) is None, 0, None, "empty reply")
    idx = df.index if isinstance(df.index, pd.DatetimeIndex) else None
    if idx is None or idx.tz is None:
        return Result(key, False, len(df), None, f"index is {type(df.index).__name__}, not a time-zone-aware DatetimeIndex")
    newest = idx.max()
    limit = MAX_AGE_DAYS.get(family, 1)
    age = (now - newest).total_seconds() / 86400
    if limit is not None and age > limit:
        return Result(key, False, len(df), newest, f"newest value {age:.1f} days old (limit {limit})")
    return Result(key, True, len(df), newest, "ok")


def run(client=None, now: pd.Timestamp | None = None) -> list[Result]:
    from src.ingest import entsoe_client, entsoe_jobs

    client = client or entsoe_client()
    now = now or pd.Timestamp.now(tz="Europe/Brussels")
    end = (now + pd.Timedelta(days=2)).normalize()            # tomorrow's prices and forecasts, once published
    start = end - pd.Timedelta(days=WINDOW_DAYS)
    return [check(k, f, start, end, now) for k, f in entsoe_jobs(client).items()]


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    res = run()
    for r in res:
        flag = "ok  " if r.ok else ("FAIL" if r.required else "warn")
        newest = f"{r.newest:%Y-%m-%d %H:%M}" if r.newest is not None else "-"
        print(f"{flag} {r.key:34s} rows {r.rows:6d}  newest {newest:16s}  {r.note}")
    bad = [r.key for r in res if r.required and not r.ok]
    warn = [r.key for r in res if not r.required and not r.ok]
    print(f"\n{len(res)} queries: {len(bad)} required failed, {len(warn)} other failed")
    if bad:
        print("required queries failed: " + ", ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
