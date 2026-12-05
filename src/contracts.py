"""Data contracts for the published files (ADR-0003 #6).

The dashboard, the API, the front end and the morning brief all read the same CSV files. A contract names the columns a
file must have and the rules its rows must keep; `check` returns the broken rules (empty = fine). The daily run checks the
forecast before publishing it (a broken forecast stops the run instead of reaching every reader), and the dashboard's
loader logs a broken contract instead of drawing wrong numbers silently.

    contracts.check("forecast_next_day.csv", df)   ->  ["p10_eur_mwh above forecast_eur_mwh in 2 rows", ...]
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

Rule = Callable[[pd.DataFrame], str | None]          # returns a message when broken


class ContractError(ValueError):
    """A file breaks its contract."""


@dataclass(frozen=True)
class Contract:
    columns: tuple[str, ...]
    rules: tuple[Rule, ...] = field(default=())
    min_rows: int = 0
    max_rows: int | None = None


def _finite(col: str) -> Rule:
    def rule(d: pd.DataFrame) -> str | None:
        v = pd.to_numeric(d[col], errors="coerce")
        n = int((~np.isfinite(v.to_numpy(dtype=float))).sum())
        return f"{col} not a finite number in {n} rows" if n else None
    return rule


def _ordered(lo: str, hi: str) -> Rule:
    def rule(d: pd.DataFrame) -> str | None:
        a, b = pd.to_numeric(d[lo], errors="coerce"), pd.to_numeric(d[hi], errors="coerce")
        n = int((a > b + 1e-6).sum())
        return f"{lo} above {hi} in {n} rows" if n else None
    return rule


def _one_value(col: str) -> Rule:
    def rule(d: pd.DataFrame) -> str | None:
        n = d[col].astype(str).nunique()
        return f"{col} has {n} different values" if n != 1 else None
    return rule


def _in(col: str, allowed: set[str]) -> Rule:
    def rule(d: pd.DataFrame) -> str | None:
        bad = sorted(set(d[col].astype(str)) - allowed)
        return f"{col} has unexpected values {bad}" if bad else None
    return rule


def _probability(col: str, unless_naive: bool = True) -> Rule:
    def rule(d: pd.DataFrame) -> str | None:
        v = pd.to_numeric(d[col], errors="coerce")
        if unless_naive and "model_used" in d:
            v = v[d["model_used"].astype(str) != "naive"]          # the backup forecast has no spike model
        n = int((v.isna() | (v < 0) | (v > 1)).sum())
        return f"{col} outside [0, 1] or missing in {n} rows" if n else None
    return rule


def _unique(cols: list[str]) -> Rule:
    def rule(d: pd.DataFrame) -> str | None:
        n = int(d.duplicated(subset=cols).sum())
        return f"{n} duplicate rows on {cols}" if n else None
    return rule


MODELS = {"ensemble", "lightgbm", "naive"}
CONTRACTS: dict[str, Contract] = {
    "forecast_next_day.csv": Contract(
        columns=("timestamp_utc", "time_local", "delivery_day", "forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh",
                 "spike_probability", "model_used", "generated_at"),
        rules=(_finite("forecast_eur_mwh"), _finite("p10_eur_mwh"), _finite("p90_eur_mwh"),
               _ordered("p10_eur_mwh", "forecast_eur_mwh"), _ordered("forecast_eur_mwh", "p90_eur_mwh"),
               _one_value("delivery_day"), _in("model_used", MODELS), _probability("spike_probability"),
               _unique(["timestamp_utc"])),
        min_rows=23, max_rows=25),                       # 23 / 25 hours on the clock-change days
    "forecast_log.csv": Contract(
        columns=("timestamp_utc", "delivery_day", "forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh", "generated_at_utc", "is_live"),
        rules=(_finite("forecast_eur_mwh"), _unique(["timestamp_utc"]))),
    "live_track_record.csv": Contract(
        columns=("delivery_day", "hours", "mae_model", "mae_naive"),
        rules=(_unique(["delivery_day"]),)),
}


def check(name: str, df: pd.DataFrame) -> list[str]:
    """Broken rules of `name`'s contract for `df` (a file without a contract has none)."""
    c = CONTRACTS.get(name)
    if c is None:
        return []
    d = df.reset_index() if df.index.name in c.columns else df
    missing = [col for col in c.columns if col not in d.columns]
    if missing:
        return [f"missing columns {missing}"]
    problems = []
    if len(d) < c.min_rows or (c.max_rows is not None and len(d) > c.max_rows):
        problems.append(f"{len(d)} rows, expected {c.min_rows}-{c.max_rows if c.max_rows is not None else 'any'}")
    if len(d):
        problems += [p for rule in c.rules if (p := rule(d))]
    return problems


def require(name: str, df: pd.DataFrame) -> None:
    problems = check(name, df)
    if problems:
        raise ContractError(f"{name}: " + "; ".join(problems))
