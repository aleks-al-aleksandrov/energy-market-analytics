"""Read-only DuckDB analytical store (ADR-0002, item 5): one file to query the live record, prices and gas flows with SQL.

The Parquet cache and reports/ stay the source of truth (ADR-0001). This file is rebuilt from them on every run into a temp
file and swapped in, so it is never half-written, and nothing in the forecast path reads it. Queries open it read-only.

Tables
    prices_bg_hourly   published BG day-ahead price per UTC hour (mean of the 15-minute prices since Oct 2025)
    gas_flows          ENTSOG daily flows (src/entsog.py), long: gas_day, series, gwh, last_update_utc
    excluded_days      live days left out of the live record (live_alarm.json + forecast_log price gaps)
    <report>           every CSV in REPORT_TABLES that exists (forecast_log, live_track_record, live_battery, ...)
Views
    live_hourly        each live forecast hour with the published price and "same hour yesterday"
    live_daily         per delivery day: hours, MAE of the model and of naive, bias (actual minus forecast), excluded
    live_monthly       per month, counted days only: days, MAE, naive MAE, skill

Usage: python -m src.warehouse                    build data/processed/warehouse.duckdb
       python -m src.warehouse "SELECT * FROM live_monthly"
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from src import config as C

log = logging.getLogger("warehouse")
PATH = C.DATA_PROCESSED / "warehouse.duckdb"
REPORT_TABLES = ["forecast_log", "live_track_record", "live_battery", "scorecard", "band_log", "band_scores",
                 "input_vintage", "entsog_vintage", "market_recent", "member_log", "live_detail"]

VIEWS = """
CREATE VIEW live_forecasts AS
    SELECT CAST(timestamp_utc AS TIMESTAMPTZ) AS ts, CAST(delivery_day AS DATE) AS delivery_day, forecast_eur_mwh,
           p10_eur_mwh, p90_eur_mwh, model_trained_until
    FROM forecast_log WHERE lower(CAST(is_live AS VARCHAR)) = 'true';
CREATE VIEW live_hourly AS
    SELECT f.*, p.price AS actual, n.price AS naive,
           f.delivery_day IN (SELECT day FROM excluded_days) AS excluded
    FROM live_forecasts f
    JOIN prices_bg_hourly p ON p.ts = f.ts
    LEFT JOIN prices_bg_hourly n ON n.ts = f.ts - INTERVAL 24 HOUR;
CREATE VIEW live_daily AS
    SELECT delivery_day, count(*) AS hours, avg(abs(actual - forecast_eur_mwh)) AS mae_model,
           avg(abs(actual - naive)) AS mae_naive, avg(actual - forecast_eur_mwh) AS bias, avg(actual) AS avg_price,
           avg(CASE WHEN actual BETWEEN p10_eur_mwh AND p90_eur_mwh THEN 1.0 ELSE 0.0 END) AS coverage_10_90,
           any_value(excluded) AS excluded
    FROM live_hourly GROUP BY delivery_day;
CREATE VIEW live_monthly AS
    SELECT strftime(delivery_day, '%Y-%m') AS month, count(*) AS days, avg(mae_model) AS mae_model,
           avg(mae_naive) AS mae_naive, 1 - sum(mae_model) / sum(mae_naive) AS skill
    FROM live_daily WHERE NOT excluded AND hours >= 23 GROUP BY 1 ORDER BY 1;
"""


def _prices() -> pd.DataFrame:
    from src.ingest import load_raw
    raw = load_raw("prices/BG")
    if not len(raw):
        return pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns, UTC]"), "price": pd.Series(dtype=float)})
    s = raw.iloc[:, 0].resample("1h").mean().dropna()
    return pd.DataFrame({"ts": s.index.tz_convert("UTC"), "price": s.to_numpy()})


def _excluded() -> pd.DataFrame:
    days: set[str] = set()
    alarm = C.REPORTS / "live_alarm.json"
    if alarm.exists():
        days |= set(json.loads(alarm.read_text()).get("excluded_days", []))
    fl = C.REPORTS / "forecast_log.csv"
    if fl.exists():
        g = pd.read_csv(fl, usecols=lambda c: c in ("delivery_day", "price_gap_hours"))
        if "price_gap_hours" in g:
            days |= set(g.loc[pd.to_numeric(g["price_gap_hours"], errors="coerce").fillna(0) > 0, "delivery_day"].astype(str))
    return pd.DataFrame({"day": pd.to_datetime(sorted(days)).date if days else pd.Series(dtype="object")})


def _gas() -> pd.DataFrame:
    files = sorted((C.DATA_RAW / "entsog").glob("BG_flows_*.parquet"))
    if not files:
        return pd.DataFrame(columns=["gas_day", "series", "gwh", "last_update_utc", "flow_status"])
    long = pd.concat([pd.read_parquet(f) for f in files])
    return long.sort_values("last_update_utc").drop_duplicates(["gas_day", "series"], keep="last").reset_index(drop=True)


def build(path: Path = PATH, prices: pd.DataFrame | None = None, gas: pd.DataFrame | None = None,
          excluded: pd.DataFrame | None = None, reports: Path | None = None) -> dict[str, int]:
    """Rebuild the store from the source files; returns the row count of every table. Arguments override sources (tests)."""
    import duckdb

    reports = reports or C.REPORTS
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".building.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    counts = {}
    try:
        frames = {"prices_bg_hourly": _prices() if prices is None else prices, "gas_flows": _gas() if gas is None else gas,
                  "excluded_days": _excluded() if excluded is None else excluded}
        for name, df in frames.items():
            con.register("_df", df)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM _df")
            con.unregister("_df")
        for name in REPORT_TABLES:
            p = reports / f"{name}.csv"
            if p.exists():
                con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_csv(?, header = true, sample_size = -1)", [str(p)])
        if "forecast_log" in [r[0] for r in con.execute("SHOW TABLES").fetchall()]:
            con.execute(VIEWS)
        for (name,) in con.execute("SHOW TABLES").fetchall():
            counts[name] = con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
    finally:
        con.close()
    os.replace(tmp, path)                                                    # atomic swap: readers never see a partial file
    return counts


def query(sql: str, path: Path = PATH) -> pd.DataFrame:
    import duckdb
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(sql).df()


def check(path: Path = PATH) -> pd.DataFrame:
    """SQL live record against the pandas one (reports/live_track_record.csv): per-day MAE differences."""
    return query("""SELECT d.delivery_day, d.hours, d.mae_model, CAST(t.mae_model AS DOUBLE) AS mae_track,
                           abs(d.mae_model - CAST(t.mae_model AS DOUBLE)) AS diff
                    FROM live_daily d JOIN live_track_record t ON CAST(t.delivery_day AS DATE) = d.delivery_day
                    ORDER BY diff DESC""", path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) > 1:
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(query(" ".join(sys.argv[1:])).to_string(index=False))
        return
    import duckdb

    counts = build()
    log.info("warehouse %s: %s", PATH.name, ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    try:
        c = check()
        log.info("SQL live record vs track record: %d days, largest MAE difference %.3f EUR/MWh", len(c),
                 c["diff"].max() if len(c) else 0.0)
    except (duckdb.Error, KeyError, ValueError) as exc:                     # no live days yet: table or column missing
        log.info("live cross-check skipped: %s", str(exc)[:100])


if __name__ == "__main__":
    from src.steps import as_step
    as_step("warehouse", main)          # one step of the run manifest (src/steps.py)
