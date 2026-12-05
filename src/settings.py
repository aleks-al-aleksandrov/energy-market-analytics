"""Typed settings for the daily run (ADR-0003 #27): one frozen place for the operational rules.

    from src.settings import SETTINGS
    SETTINGS.run.budget_minutes        # extras stop starting this long before gate closure

The market facts and paths stay in src/config.py (zones, time zones, weather points, data home), which every module has
always imported; this file holds the rules ADR-0003 added, each with the reason it has that value. The modules that apply a
rule read it from here (src/steps.py, src/fallback.py, src/slo.py, src/quality.py, src/registry.py), so a rule changes in
one place and a test can see all of them. Frozen stdlib dataclasses: no extra dependency (the dashboard host installs only
the light requirements).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Gate:
    tz: str = "Europe/Brussels"           # SDAC gate closure is set in Brussels time
    hour: int = 12                        # 12:00 on D-1


@dataclass(frozen=True)
class RunRules:
    budget_minutes: int = 60              # extras are skipped from gate closure minus this, so a slow day still publishes
    last_chance_minutes: int = 150        # from here data failures publish the backup instead of waiting for a retry
                                          # (08:30 UTC in winter: the 08:40 UTC external trigger is the last planned run)
    keep_model_hashes: int = 30           # recorded hashes per model file (the cache can hold an older snapshot)


@dataclass(frozen=True)
class Backup:
    chain: tuple[str, ...] = ("ensemble", "lightgbm", "naive")
    min_hours: int = 20                   # a source day for the naive copy needs this many published hours
    band_days: int = 30                   # the naive band comes from that rule's errors over this many days


@dataclass(frozen=True)
class Reliability:
    target: float = 0.98                  # share of days with a live forecast on time
    window_days: int = 30
    margin_minutes: int = 30              # on time = complete by gate closure minus this (11:30 Brussels)


@dataclass(frozen=True)
class Quality:
    window_days: int = 7                  # price history the forecast uses most
    stuck_hours: int = 12                 # same value this long = a frozen feed (zeros in solar / wind excepted)
    min_coverage: float = 0.9
    price_range: tuple[float, float] = (-500.0, 4000.0)      # SDAC harmonised min / max clearing price


@dataclass(frozen=True)
class Settings:
    gate: Gate = field(default_factory=Gate)
    run: RunRules = field(default_factory=RunRules)
    backup: Backup = field(default_factory=Backup)
    reliability: Reliability = field(default_factory=Reliability)
    quality: Quality = field(default_factory=Quality)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


SETTINGS = Settings()
