"""Day parts fixed in docs/experiments/2026-12-shadow-adr0004.md, by the Sofia-time start of the delivery period:
night 22:00-05:59, morning 06:00-09:59, midday 10:00-16:59, evening 17:00-21:59."""
from __future__ import annotations

import numpy as np
import pandas as pd

PARTS = {"night": (22, 6), "morning": (6, 10), "midday": (10, 17), "evening": (17, 22)}   # Sofia start hour, [from, to)
TARGET_MISS, MISS_TOL = 0.10, 0.05        # band route: each side's miss rate within 5 points of 10 %


def day_part(idx: pd.DatetimeIndex) -> np.ndarray:
    """Day part of each delivery period, by the Sofia-time hour it starts in."""
    h = pd.DatetimeIndex(idx).tz_convert("Europe/Sofia").hour.to_numpy()
    out = np.empty(len(h), dtype=object)
    for name, (a, b) in PARTS.items():
        out[(h >= a) & (h < b) if a < b else (h >= a) | (h < b)] = name
    return out
