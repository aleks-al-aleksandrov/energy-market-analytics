"""One way to write an hour: Sofia-time delivery periods such as 17–18.

Part of the design system in theme.py, which re-exports every name here: pages call T.<name>. Import
theme, not this module, so the palette and the session state are set up first."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from i18n import tr

# Every hour on every page is a delivery period in Sofia time, written start–end: "17–18" is the hour from 17:00 to 18:00.
# A delivery day runs 00:00–24:00 CET, which is 01:00–01:00 Sofia time, so its hours read 01–02 … 23–00, 00–01.
HOUR_NOTE = "Hours are Sofia time; 17–18 is the hour from 17:00 to 18:00."


def hour_label(h: int) -> str:
    """Delivery period that starts at local hour h: 17 -> '17–18', 23 -> '23–00'."""
    h = int(h) % 24
    return f"{h:02d}–{(h + 1) % 24:02d}"


def hour_axis(fig: go.Figure, axis: str = "x", step: int = 3, title: bool = True, **kw) -> None:
    """Numeric hour-of-day axis (0..23, local start hour) labelled with delivery periods: 00–01, 03–04, ..."""
    vals = list(range(0, 24, step))
    upd = dict(tickmode="array", tickvals=vals, ticktext=[hour_label(h) for h in vals], **kw)
    if title:
        upd["title"] = tr("hour (Sofia time)")
    (fig.update_xaxes if axis == "x" else fig.update_yaxes)(**upd)


def hour_labels(times) -> list[str]:
    """Delivery-period labels for timestamps or 'YYYY-MM-DD HH:MM' strings in local time."""
    return [hour_label(pd.Timestamp(t).hour) for t in times]


def hour_runs(hours) -> str:
    """Local start hours as ranges: [3, 4, 5, 17] -> '03–06, 17–18' (written in the order given, consecutive hours merged)."""
    hs = [int(h) % 24 for h in hours]
    if not hs:
        return ""
    runs, start, prev = [], hs[0], hs[0]
    for h in hs[1:] + [None]:
        if h is not None and h == (prev + 1) % 24:
            prev = h
            continue
        runs.append(f"{start:02d}–{(prev + 1) % 24:02d}")
        if h is not None:
            start = prev = h
    return ", ".join(runs)
