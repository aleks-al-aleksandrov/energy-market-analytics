"""Named steps of a pipeline run, with a manifest (ADR-0003 #3, #14, #16).

    run = Run("predict_next_day", delivery_day="2026-12-06")
    run.step("live alarm", live_alarm.update)                 # optional: a failure is recorded, the run goes on
    out = run.step("forecast", make_forecast, required=True)  # required: a failure is recorded, then raised
    run.finish()

Every step ends as ok / skipped / failed with its duration and, on failure, the exception type and a short message.
`reports/run_manifest.json` holds the latest run (all python entry points of one workflow run share it through
GITHUB_RUN_ID); `reports/run_log.csv` keeps one row per step for every run.

Time budget: skippable steps (by default every step that is not required) are skipped once the clock passes `deadline`
(by default 60 minutes before gate closure), so a slow day still publishes; on Linux a skippable step can also be given its
own timeout. Resume: with `resume=True`, a skippable step already recorded as ok for the same delivery day is skipped (a
forced re-run does not repeat it). Steps whose failure is tolerated because a backup exists, but which must always run
(the model forecast), pass skippable=False.

    python -m src.steps              # the latest manifest as Markdown (the failure issue quotes it)
"""
from __future__ import annotations

import json
import logging
import os
import signal
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd

from src import clock
from src import config as C
from src.settings import SETTINGS

log = logging.getLogger("steps")
MANIFEST = C.REPORTS / "run_manifest.json"
RUN_LOG = C.REPORTS / "run_log.csv"
LOG_COLUMNS = ["run_id", "run_name", "delivery_day", "step", "status", "optional", "started_utc", "seconds", "error_type", "error"]
BUDGET_MINUTES = SETTINGS.run.budget_minutes      # skippable steps stop starting this long before gate closure
T = TypeVar("T")


class StepTimeout(TimeoutError):
    """An optional step ran past its own time limit."""


@dataclass
class StepResult:
    name: str
    status: str                       # ok | skipped | failed
    optional: bool
    started_utc: str
    seconds: float
    error_type: str = ""
    error: str = ""
    detail: dict[str, Any] = field(default_factory=dict)


def run_id() -> str:
    gh = os.environ.get("GITHUB_RUN_ID")
    return f"gh-{gh}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}" if gh else f"local-{clock.now():%Y%m%dT%H%M%S}"


def _short(exc: BaseException) -> str:
    from src.redact import redact
    return redact(str(exc)).replace("\n", " ")[:200]


@contextmanager
def _time_limit(seconds: int | None) -> Iterator[None]:
    """SIGALRM-based limit (Linux runner); a no-op where the platform has no SIGALRM (Windows)."""
    if not seconds or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _raise(signum: int, frame: Any) -> None:
        raise StepTimeout(f"step exceeded {seconds} s")

    old = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def recording() -> bool:
    """Manifest and run log are written on GitHub Actions and under EMA_HOME (tests, what-if runs). A local run in the real
    checkout leaves the published files alone (they are the daily workflow's record)."""
    return os.environ.get("GITHUB_ACTIONS") == "true" or bool(os.environ.get("EMA_HOME"))


class Run:
    def __init__(self, name: str, delivery_day: str | None = None, deadline: pd.Timestamp | None = None,
                 resume: bool = False, manifest: Path | None = None, run_log: Path | None = None) -> None:
        self.name, self.delivery_day, self.resume = name, delivery_day, resume
        on = recording()
        self.manifest_path = manifest if manifest is not None else (MANIFEST if on else None)
        self.log_path = run_log if run_log is not None else (RUN_LOG if on else None)
        self.id = run_id()
        self.started = clock.now()
        if deadline is None and delivery_day:
            deadline = clock.gate_closure(delivery_day) - pd.Timedelta(minutes=BUDGET_MINUTES)
        self.deadline = deadline
        self.results: list[StepResult] = []
        self.facts: dict[str, Any] = {}
        self._previous = self._load()

    # ------------------------------------------------------------------------------------------------------------ io
    def _load(self) -> dict[str, Any]:
        if self.manifest_path is not None and self.manifest_path.exists():
            try:
                m: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                return m
            except (OSError, ValueError):
                return {}
        return {}

    def _done_earlier(self, step: str) -> bool:
        """Was `step` ok for this delivery day in an earlier run (manifest or run log)?"""
        if not self.delivery_day:
            return False
        if self.log_path is not None and self.log_path.exists():
            try:
                lg = pd.read_csv(self.log_path, dtype=str)
                hit = lg[(lg["delivery_day"] == self.delivery_day) & (lg["step"] == step) & (lg["status"] == "ok")
                         & (lg["run_name"] == self.name) & (lg["run_id"] != self.id)]
                return not hit.empty
            except (OSError, ValueError, KeyError):
                return False
        return False

    # --------------------------------------------------------------------------------------------------------- steps
    def step(self, name: str, fn: Callable[..., T], *args: Any, required: bool = False, skippable: bool | None = None,
             timeout_s: int | None = None, **kwargs: Any) -> T | None:
        """Run one named step.

        required   a failure is recorded, the manifest written, and the exception raised (the run stops)
        skippable  the time budget and --resume may skip it (default: every step that is not required). Pass False for a
                   step whose failure is tolerated because a backup exists but which must not be skipped (the model forecast).
        """
        start, t0 = clock.now(), time.perf_counter()
        if skippable is None:
            skippable = not required
        if skippable:
            if self.deadline is not None and start >= self.deadline:
                self._skip(name, start, f"time budget: past {self.deadline.tz_convert(clock.GATE_TZ):%H:%M} Brussels")
                return None
            if self.resume and self._done_earlier(name):
                self._skip(name, start, "done earlier for this delivery day")
                return None
        try:
            with _time_limit(timeout_s if skippable else None):
                value = fn(*args, **kwargs)
        except Exception as exc:          # recorded with its type; re-raised only for required steps
            self.results.append(StepResult(name, "failed", not required, start.isoformat(), round(time.perf_counter() - t0, 2),
                                           type(exc).__name__, _short(exc)))
            log.warning("step %s failed (%s): %s", name, type(exc).__name__, _short(exc))
            if required:
                self.finish()
                raise
            return None
        self.results.append(StepResult(name, "ok", not required, start.isoformat(), round(time.perf_counter() - t0, 2)))
        return value

    def _skip(self, name: str, start: pd.Timestamp, why: str) -> None:
        self.results.append(StepResult(name, "skipped", True, start.isoformat(), 0.0, detail={"reason": why}))
        log.info("step %s skipped: %s", name, why)

    def note(self, **facts: Any) -> None:
        """Facts about the run (model used, input vintages, ...) for the manifest."""
        self.facts.update(facts)

    # -------------------------------------------------------------------------------------------------------- finish
    @property
    def status(self) -> str:
        if any(r.status == "failed" and not r.optional for r in self.results):
            return "failed"
        if any(r.status == "failed" for r in self.results) or self.facts.get("model_used", "ensemble") != "ensemble":
            return "degraded"
        return "ok"

    def finish(self) -> dict[str, Any]:
        mine = [asdict(r) for r in self.results]
        prev = self._previous if self._previous.get("run_id") == self.id else {}
        parts = [p for p in prev.get("parts", []) if p.get("run_name") != self.name]
        parts.append({"run_name": self.name, "status": self.status, "steps": mine, "facts": self.facts})
        worst = "failed" if any(p["status"] == "failed" for p in parts) else "degraded" if any(p["status"] == "degraded" for p in parts) else "ok"
        manifest = {"run_id": self.id, "delivery_day": self.delivery_day or prev.get("delivery_day"),
                    "started_utc": prev.get("started_utc", self.started.isoformat()), "updated_utc": clock.now().isoformat(),
                    "status": worst,
                    "deadline_utc": self.deadline.isoformat() if self.deadline is not None else prev.get("deadline_utc"),
                    "parts": parts}
        if self.manifest_path is None or self.log_path is None:
            return manifest
        self.manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        rows = pd.DataFrame([{"run_id": self.id, "run_name": self.name, "delivery_day": self.delivery_day or "",
                              "step": r.name, "status": r.status, "optional": r.optional, "started_utc": r.started_utc,
                              "seconds": r.seconds, "error_type": r.error_type, "error": r.error} for r in self.results],
                            columns=LOG_COLUMNS)
        if self.log_path.exists():
            old = pd.read_csv(self.log_path, dtype=str)
            old = old[~((old["run_id"] == self.id) & (old["run_name"] == self.name))]   # finish() twice: keep the last
            rows = pd.concat([old, rows.astype(str)], ignore_index=True)
        rows.to_csv(self.log_path, index=False)
        return manifest


def as_step[T](name: str, fn: Callable[[], T]) -> T | None:
    """Run a module's main() as one step of this workflow run's manifest (montecarlo, export_api, ...). A failure is
    recorded, then raised, so the process still exits non-zero."""
    run = Run(name)
    value = run.step("main", fn, required=True)
    run.finish()
    return value


def markdown(manifest: dict[str, Any] | None) -> str:
    """The manifest as a Markdown table (GitHub job summary, failure issue)."""
    if not manifest:
        return ""
    lines = [f"**Run {manifest.get('run_id', '')}** for delivery day {manifest.get('delivery_day', '')}: "
             f"**{manifest.get('status', '')}**", "", "| part | step | status | seconds | error |", "|---|---|---|---:|---|"]
    for p in manifest.get("parts", []):
        for s in p.get("steps", []):
            err = f"{s['error_type']}: {s['error']}" if s.get("error_type") else s.get("detail", {}).get("reason", "")
            lines.append(f"| {p['run_name']} | {s['name']} | {s['status']} | {s['seconds']} | {str(err).replace('|', '/')} |")
    facts = {k: v for p in manifest.get("parts", []) for k, v in p.get("facts", {}).items()}
    if facts:
        lines += ["", "Facts: " + ", ".join(f"{k} = {v}" for k, v in facts.items())]
    return "\n".join(lines)


def read(path: Path = MANIFEST) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        m: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return m
    except (OSError, ValueError):
        return {}


def summary(manifest: dict[str, Any] | None) -> str:
    """One line for the morning brief: '12 steps: 11 ok, 1 failed (shadow forecasts: KeyError)'."""
    if not manifest:
        return ""
    steps = [s for p in manifest.get("parts", []) for s in p.get("steps", [])]
    if not steps:
        return ""
    n = {k: sum(s["status"] == k for s in steps) for k in ("ok", "skipped", "failed")}
    text = f"{len(steps)} steps: {n['ok']} ok" + (f", {n['skipped']} skipped" if n["skipped"] else "") + (f", {n['failed']} failed" if n["failed"] else "")
    failed = [f"{s['name']}: {s['error_type']}" for s in steps if s["status"] == "failed"]
    return text + (f" ({'; '.join(failed)})" if failed else "")


if __name__ == "__main__":
    print(markdown(read()) or "no run manifest yet")
