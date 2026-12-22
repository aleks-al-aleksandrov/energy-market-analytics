"""Live/back-test parity (B2): was the live forecast fed the same features the back-test path builds?

src/skew.py flags live values that are missing or outside the training range. It cannot see a value that is in range but
was built differently (a join on the wrong hour, a revision the live run never saw, a step only the live run applies).
This module closes that gap in two halves:

    record(f, features, day)    the daily run keeps the delivery day's model feature rows, as fed to the model
                                (reports/live_features.csv, the last KEEP_DAYS delivery days: the check needs yesterday only,
                                and the file is committed every day)
    check(h, day)               a later run rebuilds that day's features through the back-test path from the as-of view of
                                the inputs (src/asof.py: what was visible when the live run recorded them) and compares
                                them hour by hour (reports/parity.csv, one row per feature that differs, or one row
                                `(none)` for a day without a difference, so that checked days can be counted)

A difference has one of two causes: the live path builds a feature differently (a bug: fix it), or an input outside the
as-of record was revised after the run. Since B1 the record holds every input of the delivery day (prices of the 7 days
before, TSO and regional forecasts, weather forecast, capacities, fuels), so what is left outside is older history
(a price revised more than 7 days back, the weather archive). The check
reports and notes the run; it does not stop the forecast. Rule fixed before any result (10 Dec 2026): after 14 delivery
days with a check, a feature that differs on 3 or more of them is an open defect in docs/ops/runbook.md, and the owner
decides whether a difference fails the run. verdict() applies that rule.

Usage: called by predict_next_day; `python -m src.parity` prints the recent results.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import asof, clock
from src import config as C

log = logging.getLogger("parity")
LIVE_NAME, OUT_NAME = "live_features.csv", "parity.csv"       # in C.REPORTS, resolved at call time
KEEP_DAYS = 3
NO_DIFFERENCE = "(none)"
RULE_DAYS, RULE_HITS = 14, 3                                # the rule above, fixed on 10 Dec 2026
ABS_TOL = 0.01          # EUR/MWh, MW, degrees: below this is rounding
REL_TOL = 1e-4
COLUMNS = ["delivery_day", "feature", "hours", "hours_differ", "max_abs_diff", "live_mean", "rebuilt_mean", "checked_at_utc"]


def _naive(day: pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(day)
    return (day.tz_localize(None) if day.tzinfo else day).normalize()


def record(f: pd.DataFrame, features: list[str], day: pd.Timestamp, seen_at: pd.Timestamp | None = None,
           out: Path | None = None) -> dict[str, object]:
    """Append the delivery day's feature rows of `f` (index: UTC hours) to reports/live_features.csv."""
    out = out or C.REPORTS / LIVE_NAME
    seen_at = seen_at or clock.now()
    d = _naive(day)
    rows = f.loc[f["delivery_day"] == d, [c for c in features if c in f]].copy()
    rows.insert(0, "seen_at_utc", str(pd.Timestamp(seen_at)))
    rows.insert(0, "delivery_day", str(d.date()))
    rows.index = pd.DatetimeIndex(rows.index, name="timestamp_utc")
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    if len(old):
        cutoff = str((d - pd.Timedelta(days=KEEP_DAYS)).date())
        old = old[(old["delivery_day"].astype(str) != str(d.date())) & (old["delivery_day"].astype(str) > cutoff)]
    new = rows.reset_index()
    new["timestamp_utc"] = new["timestamp_utc"].astype(str)
    pd.concat([x for x in (old, new) if len(x)], ignore_index=True).to_csv(out, index=False, float_format="%.7g")
    return {"hours": len(rows), "features": rows.shape[1] - 2}


def logged(day: pd.Timestamp, path: Path | None = None) -> pd.DataFrame:
    """The recorded live feature rows of `day` (UTC index), with `seen_at_utc` in attrs; empty if none."""
    path = path or C.REPORTS / LIVE_NAME
    if not path.exists():
        return pd.DataFrame()
    d = pd.read_csv(path)
    d = d[d["delivery_day"].astype(str) == str(_naive(day).date())]
    if d.empty:
        return pd.DataFrame()
    seen = pd.Timestamp(d["seen_at_utc"].iloc[0])
    out = d.drop(columns=["delivery_day", "seen_at_utc"]).set_index("timestamp_utc")
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index, utc=True))
    out.attrs["seen_at_utc"] = seen
    return out


def gate_closure_view(h: pd.DataFrame, d_start: pd.Timestamp) -> pd.DataFrame:
    """The steps predict_next_day applies to the hourly frame before building features: no price of day D or later is
    visible, and recent price gaps are filled by the production rule."""
    from src import gaps
    h = h.copy()
    price_cols = [c for c in h.columns if c.startswith("price_")]
    h.loc[h.index >= d_start, price_cols] = np.nan
    if gaps.recent_gap_hours(h, d_start, days=3) and gaps.production_rule() == "persist":
        h, _ = gaps.fill_recent_gaps(h, d_start)
    return h


def rebuild(h: pd.DataFrame, day: pd.Timestamp, seen_at: pd.Timestamp, vintages: pd.DataFrame | None = None) -> pd.DataFrame:
    """The delivery day's feature rows built through the back-test path from the inputs as visible at `seen_at`."""
    from src.features import MARKET_TZ
    from src.res_proxy import production_features
    d_start, d_end = clock.day_bounds(_naive(day), MARKET_TZ)
    view = asof.replay(h[h.index < d_end], seen_at, vintages)
    f = production_features(gate_closure_view(view, d_start))
    return f.loc[f["delivery_day"] == _naive(day)]


def compare(live: pd.DataFrame, rebuilt: pd.DataFrame) -> pd.DataFrame:
    """Per feature: hours compared, hours that differ beyond tolerance (a value on one side only counts), largest gap."""
    idx = live.index.intersection(rebuilt.index)
    rows = []
    for c in live.columns:
        a = pd.to_numeric(live.loc[idx, c], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(rebuilt[c].reindex(idx), errors="coerce").to_numpy(dtype=float) if c in rebuilt \
            else np.full(len(idx), np.nan)
        both = ~np.isnan(a) & ~np.isnan(b)
        one = np.isnan(a) != np.isnan(b)
        gap = np.where(both, np.abs(a - b), 0.0)
        differ = one | (both & (gap > ABS_TOL + REL_TOL * np.abs(b)))
        rows.append({"feature": c, "hours": len(idx), "hours_differ": int(differ.sum()),
                     "max_abs_diff": round(float(gap.max()), 4) if len(gap) else 0.0,
                     "live_mean": round(float(np.nanmean(a)), 4) if (~np.isnan(a)).any() else np.nan,
                     "rebuilt_mean": round(float(np.nanmean(b)), 4) if (~np.isnan(b)).any() else np.nan})
    return pd.DataFrame(rows, columns=["feature", "hours", "hours_differ", "max_abs_diff", "live_mean", "rebuilt_mean"])


def verdict(p: pd.DataFrame) -> dict[str, object]:
    """The rule: over the first RULE_DAYS checked days, a feature that differs on RULE_HITS or more is an open defect."""
    days = sorted(p["delivery_day"].astype(str).unique())
    first = p[p["delivery_day"].astype(str).isin(days[:RULE_DAYS]) & (p["feature"] != NO_DIFFERENCE)]
    hits = first.groupby("feature")["delivery_day"].nunique()
    return {"days_checked": len(days), "defects": sorted(hits[hits >= RULE_HITS].index), "decided": len(days) >= RULE_DAYS}


def check(h: pd.DataFrame, day: pd.Timestamp, live_path: Path | None = None, out: Path | None = None,
          vintages: pd.DataFrame | None = None) -> dict[str, object]:
    """Rebuild the logged live features of `day` and write the features that differ to reports/parity.csv."""
    out = out or C.REPORTS / OUT_NAME
    live = logged(day, live_path)
    if live.empty:
        return {"checked": False, "reason": f"no live features recorded for {_naive(day).date()}"}
    res = compare(live, rebuild(h, day, live.attrs["seen_at_utc"], vintages))
    stamp = {"delivery_day": str(_naive(day).date()), "checked_at_utc": str(clock.now())}
    bad = res[res["hours_differ"] > 0].assign(**stamp)
    none = pd.DataFrame([{"feature": NO_DIFFERENCE, "hours": int(res["hours"].max()), "hours_differ": 0, "max_abs_diff": 0.0,
                          "live_mean": np.nan, "rebuilt_mean": np.nan} | stamp])
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=COLUMNS)
    keep = old[old["delivery_day"].astype(str) != str(_naive(day).date())]
    log_ = pd.concat([x for x in (keep, (bad if len(bad) else none)[COLUMNS]) if len(x)], ignore_index=True)
    log_.to_csv(out, index=False)
    for r in bad.head(10).to_dict("records"):
        log.warning("parity %s: %d of %d hours differ (largest %.3f; live mean %s, rebuilt %s)", r["feature"],
                    r["hours_differ"], r["hours"], r["max_abs_diff"], r["live_mean"], r["rebuilt_mean"])
    return {"checked": True, "features": len(res), "differ": int(len(bad)), "differ_names": bad["feature"].tolist()[:10]} \
        | verdict(log_)


if __name__ == "__main__":
    res = C.REPORTS / OUT_NAME
    if res.exists():
        table = pd.read_csv(res)
        print(table.tail(40).to_string(), verdict(table), sep="\n")
    else:
        print("no parity results yet")
