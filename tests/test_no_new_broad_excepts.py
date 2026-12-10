"""F3: a broad `except Exception` is allowed only where it is listed here, with the reason.

Each listed block sits at a boundary where an unknown error type must not stop the daily forecast: a network call that is
retried, an optional input whose cached copy is kept, or one output among several. Each logs the error. A new broad
except anywhere else fails this test: name the error, or run the step through src/steps.py so the failure is recorded.
(Decision, 10 Dec 2026: narrowing these unattended could turn a retried glitch into a failed daily run, so they stay,
listed.)
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ALLOWED = {                                       # file -> (count, reason)
    "src/entsog.py": (1, "ENTSOG gas flows: rate limit, network, 5xx; retried, then a named RuntimeError"),
    "src/canary.py": (1, "the weekly ENTSO-E canary: reporting any failure of any query is its job"),
    "src/export_api.py": (1, "one broken API payload must not stop the others or the forecast run"),
    "src/ingest.py": (1, "ENTSO-E / Open-Meteo monthly fetches: retried, then 'no data' or giving up, each logged"),
    "src/ingest_fuels.py": (5, "Yahoo / World Bank / OilPriceAPI fetches: retried or the cached copy is kept, each logged"),
    "src/ml_plus.py": (1, "the optional quarter-hour shape model; the hourly forecast never depends on it"),
    "src/outages.py": (1, "the outage snapshot is optional; the run carries on without it"),
    "src/redact.py": (1, "a malformed log record is left to logging's own error handling"),
    "src/retest_optional.py": (1, "a research probe that must not break a pipeline run"),
    "src/steps.py": (1, "the step runner itself: records the error type, re-raises for required steps"),
}
BROAD = re.compile(r"^\s*except\s+(Exception|BaseException)\b|^\s*except\s*:", re.M)


def test_broad_excepts_only_where_listed():
    found = Counter()
    for f in (ROOT / "src").rglob("*.py"):
        rel = f.relative_to(ROOT).as_posix()
        if rel.startswith("src/experiments/"):          # one-off research scripts, not run by the pipeline
            continue
        n = len(BROAD.findall(f.read_text(encoding="utf-8")))
        if n:
            found[rel] = n
    extra = {f: n for f, n in found.items() if n > ALLOWED.get(f, (0, ""))[0]}
    assert not extra, f"new broad except blocks (name the error or use src/steps.py): {extra}"
    gone = {f: (ALLOWED[f][0], found.get(f, 0)) for f in ALLOWED if found.get(f, 0) < ALLOWED[f][0]}
    assert not gone, f"fewer broad excepts than listed, lower the count in ALLOWED: {gone}"
