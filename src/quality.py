"""Source quality gates (ADR-0003 #21): physically impossible inputs never reach the model.

src/validate.py checks the history as a whole (coverage, staleness, a stuck price feed). This adds per-source checks on the
window the forecast actually uses (the 7 days before delivery and the delivery day's TSO forecasts):

    range     values outside what the source can produce (SDAC harmonised price limits -500 / 4000 EUR/MWh, negative load
              or generation forecasts)
    stuck     the same value for STUCK_HOURS hours in a row (a frozen feed)
    coverage  share of the window's hours with a value

Each series gets ok / warn / fail; reports/source_quality.csv keeps the latest run's table. `gate()` raises QualityGateError
when a series the model needs fails a range check: those inputs are not fed to the model, and the run publishes the
labelled backup forecast instead (src/fallback.py). Coverage and stuck values only warn: validate.py and the gap rule
(src/gaps.py) already decide what to do about missing prices.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src import config as C
from src.settings import SETTINGS

log = logging.getLogger("quality")
OUT = C.REPORTS / "source_quality.csv"
WINDOW_DAYS = SETTINGS.quality.window_days
STUCK_HOURS = SETTINGS.quality.stuck_hours
MIN_COVERAGE = SETTINGS.quality.min_coverage
# (low, high) a source can physically publish; None = no bound
RANGES: dict[str, tuple[float | None, float | None]] = {
    "price": SETTINGS.quality.price_range,   # SDAC harmonised min / max clearing price
    "load_forecast": (0.0, None),
    "wind_forecast": (0.0, None),
    "solar_forecast": (0.0, None),
}
GATED = ("price_BG", "load_forecast", "wind_forecast", "solar_forecast")
COLUMNS = ["series", "window", "hours", "coverage", "out_of_range", "longest_stuck_hours", "status", "note"]


class QualityGateError(RuntimeError):
    """An input the model needs holds values its source cannot produce."""


def _bounds(series: str) -> tuple[float | None, float | None]:
    return RANGES["price"] if series.startswith("price_") else RANGES.get(series, (None, None))


def _longest_run(s: pd.Series) -> int:
    v = s.dropna()
    if v.empty:
        return 0
    new = v.ne(v.shift()).cumsum()
    return int(new.value_counts().max())


def assess(h: pd.DataFrame, d_start: pd.Timestamp, d_end: pd.Timestamp) -> pd.DataFrame:
    rows = []
    hist = (h.index >= d_start - pd.Timedelta(days=WINDOW_DAYS)) & (h.index < d_start)
    day = (h.index >= d_start) & (h.index < d_end)
    series = [c for c in h.columns if c.startswith("price_") and c[6:] in C.PRICE_ZONES]
    series += [c for c in ("load_forecast", "wind_forecast", "solar_forecast") if c in h]
    for c in series:
        window, mask = ("7 days before delivery", hist) if c.startswith("price_") else ("delivery day", day)
        s = h.loc[mask, c]
        lo, hi = _bounds(c)
        bad = ((s < lo) if lo is not None else pd.Series(False, index=s.index)) | ((s > hi) if hi is not None else False)
        cov = float(s.notna().mean()) if len(s) else 0.0
        # solar is 0 every night and wind can sit at 0: a run of zeros in a generation forecast is not a frozen feed
        stuck = _longest_run(s[s != 0] if c in ("solar_forecast", "wind_forecast") else s)
        notes, status = [], "ok"
        if int(bad.sum()):
            status = "fail"
            notes.append(f"{int(bad.sum())} values outside [{lo}, {hi}]")
        if stuck >= STUCK_HOURS:
            status = "fail" if status == "fail" else "warn"
            notes.append(f"same value for {stuck} h")
        if cov < MIN_COVERAGE:
            status = "fail" if status == "fail" else "warn"
            notes.append(f"{100 * cov:.0f}% of hours present")
        rows.append({"series": c, "window": window, "hours": len(s), "coverage": round(cov, 3), "out_of_range": int(bad.sum()),
                     "longest_stuck_hours": stuck, "status": status, "note": "; ".join(notes)})
    return pd.DataFrame(rows, columns=COLUMNS)


def gate(h: pd.DataFrame, d_start: pd.Timestamp, d_end: pd.Timestamp, out: Path | None = None) -> pd.DataFrame:
    """Assess, write reports/source_quality.csv, and raise when a gated series holds impossible values."""
    q = assess(h, d_start, d_end)
    q.to_csv(out or OUT, index=False)
    for r in q[q["status"] != "ok"].itertuples():
        log.warning("data quality %s: %s (%s)", r.series, r.status, r.note)
    failed = q[(q["series"].isin(GATED)) & (q["out_of_range"] > 0)]
    if len(failed):
        raise QualityGateError("; ".join(f"{r.series}: {r.note}" for r in failed.itertuples()))
    return q


def clean_counts(q: pd.DataFrame) -> dict[str, int]:
    counts = q["status"].value_counts() if len(q) else pd.Series(dtype=int)
    return {k: int(counts.get(k, 0)) for k in ("ok", "warn", "fail")}
