"""Missing recent prices at forecast time, and what to do about them.

On 30 November 2026 ENTSO-E had not published the Bulgarian (and neighbouring) prices for 28-30 November when the
forecast for 1 December ran. The newest price features (yesterday's prices, yesterday's mean, the two-day lag) were all
missing, the models fell back to whatever they had learnt for missing values, and the forecast came out about
EUR 100/MWh too low in every hour.

`fill_recent_gaps` replaces each missing price hour in the days before delivery with the same hour of the most recent day
that has it ("persistence"). src/experiments/gap_experiment.py tests that rule against leaving the gaps empty; it is only used in
production because it passed that test (reports/gap_choice.json).
"""
from __future__ import annotations

import json

import pandas as pd

from src import config as C

LOOKBACK_DAYS = 7          # how far back the check looks, and how far back a fill may reach


def production_rule() -> str:
    """'persist' only if src/experiments/gap_experiment.py chose it; otherwise gaps stay empty (and the forecast is flagged)."""
    try:
        return json.loads((C.REPORTS / "gap_choice.json").read_text())["choice"]
    except (OSError, ValueError, KeyError):
        return "empty"


def price_columns(h: pd.DataFrame) -> list[str]:
    return [c for c in h.columns if c.startswith("price_")]


def recent_gap_hours(h: pd.DataFrame, d_start: pd.Timestamp, col: str = "price_BG", days: int = LOOKBACK_DAYS) -> int:
    """Hours without a price in the `days` before the delivery day starts."""
    win = h.loc[(h.index >= d_start - pd.Timedelta(days=days)) & (h.index < d_start), col]
    expected = int(pd.Timedelta(days=days) / pd.Timedelta(hours=1))
    return int(expected - win.notna().sum())


def fill_recent_gaps(h: pd.DataFrame, d_start: pd.Timestamp, days: int = LOOKBACK_DAYS) -> tuple[pd.DataFrame, int]:
    """Copy of h where each missing price hour in [d_start - days, d_start) takes the value of the same hour on the most recent
    earlier day that has one (up to `days` back). Returns the frame and the number of BG hours filled."""
    h = h.copy()
    lo = d_start - pd.Timedelta(days=days)
    filled_bg = 0
    for col in price_columns(h):
        s = h[col]
        idx = s.index[(s.index >= lo) & (s.index < d_start) & s.isna().to_numpy()]
        for t in idx:                                       # walk back day by day: the newest available same hour wins
            for j in range(1, days + 1):
                v = s.get(t - pd.Timedelta(days=j))
                if v is not None and pd.notna(v):
                    h.at[t, col] = v
                    filled_bg += col == "price_BG"
                    break
    return h, filled_bg
