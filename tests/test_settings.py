"""Typed settings (ADR-0003 #27): one frozen place, and the modules apply what it says."""
import dataclasses

import pytest

from src import clock, fallback, quality, registry, slo, steps
from src.settings import SETTINGS


def test_settings_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        SETTINGS.run.budget_minutes = 5          # type: ignore[misc]


def test_modules_read_their_rules_from_settings():
    assert steps.BUDGET_MINUTES == SETTINGS.run.budget_minutes
    assert fallback.LAST_CHANCE_MINUTES == SETTINGS.run.last_chance_minutes and fallback.CHAIN == SETTINGS.backup.chain
    assert slo.TARGET == SETTINGS.reliability.target and quality.STUCK_HOURS == SETTINGS.quality.stuck_hours
    assert registry.KEEP == SETTINGS.run.keep_model_hashes and clock.GATE_HOUR == SETTINGS.gate.hour


def test_the_rules_hang_together():
    r = SETTINGS.run
    assert r.last_chance_minutes > r.budget_minutes > SETTINGS.reliability.margin_minutes > 0
    assert SETTINGS.backup.chain[-1] == "naive" and SETTINGS.as_dict()["gate"]["tz"] == "Europe/Brussels"
