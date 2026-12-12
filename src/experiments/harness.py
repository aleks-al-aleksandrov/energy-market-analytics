"""Experiment harness (ADR-0003 #9): every study is registered before it runs, and the record can be audited.

The project's rule is that a model decision is taken by a rule fixed in advance, on the walk-forward CV months only
(holdout and live results are reported, never used to decide; the one exception is the pre-registered shadow decision).
docs/experiments/registry.json lists each study:

    name, doc            the pre-registration (docs/experiments/*.md), with the rule written before any result
    study                the module that produces the result
    results              the files the decision is read from
    decides_on           "cv" (walk-forward CV months) or "live-shadow" (the single registered exception)
    fingerprint          SHA-256 of the doc and of the study's code when registered, and the commit

    python -m src.experiments.harness --register NAME --doc docs/experiments/x.md --study src/experiments/x.py \\
           --results reports/x.csv reports/x_choice.json --decides-on cv
    python -m src.experiments.harness --audit          # exit 1 if any study breaks the rule

The audit, from git history: the doc was committed before every result file (a result that predates its registration was
not pre-registered); `decides_on` is cv, or live-shadow only for the shadow registration; the files exist. It also reports,
without failing, a study whose code changed after its result was first committed (re-running it may give other numbers).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src import clock
from src import config as C

REGISTRY = C.ROOT / "docs" / "experiments" / "registry.json"
ALLOWED = {"cv"}
LIVE_EXCEPTION = {"shadow-forecasts": "live-shadow",      # registered decisions on live (shadow) days:
                  "shadow-adr0004": "live-shadow"}        # Dec 2026, and the first one under ADR-0004


@dataclass
class Entry:
    name: str
    doc: str
    study: str
    results: list[str]
    decides_on: str = "cv"
    registered_utc: str = ""
    fingerprint: dict[str, str] = field(default_factory=dict)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else ""


def _git(*args: str) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=C.ROOT, capture_output=True, text=True, timeout=20)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def first_commit(path: str) -> str:
    """ISO time of the commit that added `path` ("" if it is not in git). No --follow: git's rename detection can take a
    new result file for a copy of a similar older one (band_recentre_choice.json for band_tail_choice.json) and date it
    to the older file's first commit."""
    out = _git("log", "--diff-filter=A", "--format=%cI", "--", path)
    return out.splitlines()[-1] if out else ""


def last_commit(path: str) -> str:
    return _git("log", "-1", "--format=%cI", "--", path)


def load(path: Path | None = None) -> list[Entry]:
    p = path or REGISTRY
    if not p.exists():
        return []
    return [Entry(**e) for e in json.loads(p.read_text(encoding="utf-8"))["experiments"]]


def save(entries: list[Entry], path: Path | None = None) -> None:
    doc = {"about": "Pre-registered studies (src/experiments/harness.py, ADR-0003 #9). Audit: python -m src.experiments.harness --audit",
           "experiments": [asdict(e) for e in sorted(entries, key=lambda e: e.registered_utc)]}
    (path or REGISTRY).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def register(name: str, doc: str, study: str, results: list[str], decides_on: str = "cv",
             path: Path | None = None) -> Entry:
    entries = load(path)
    if any(e.name == name for e in entries):
        raise ValueError(f"{name} is already registered: a changed plan is a new registration with its own name")
    if not (C.ROOT / doc).exists():
        raise FileNotFoundError(f"write the pre-registration first: {doc}")
    e = Entry(name, doc, study, results, decides_on, clock.now().isoformat(timespec="seconds"),
              {"doc_sha256": _sha(C.ROOT / doc), "study_sha256": _sha(C.ROOT / study), "commit": _git("rev-parse", "--short=12", "HEAD")})
    save(entries + [e], path)
    return e


@dataclass
class Finding:
    name: str
    level: str          # error | note
    message: str


def audit_entry(e: Entry) -> list[Finding]:
    out: list[Finding] = []
    if e.decides_on not in ALLOWED and LIVE_EXCEPTION.get(e.name) != e.decides_on:
        out.append(Finding(e.name, "error", f"decides on {e.decides_on!r}: only the CV months may decide (ADR-0003, project rule)"))
    doc_time = first_commit(e.doc)
    if not doc_time:
        out.append(Finding(e.name, "error", f"{e.doc} is not in git: the registration must be committed"))
    for r in e.results:
        if not (C.ROOT / r).exists():
            out.append(Finding(e.name, "error", f"result {r} is missing"))
            continue
        t = first_commit(r)
        if doc_time and t and t < doc_time:
            out.append(Finding(e.name, "error", f"{r} was first committed {t}, before the registration {doc_time}"))
    code_time = last_commit(e.study)
    first_result = min((first_commit(r) for r in e.results if first_commit(r)), default="")
    if code_time and first_result and code_time > first_result:
        out.append(Finding(e.name, "note", f"{e.study} changed after its first result ({code_time}): a re-run may differ"))
    return out


def audit(entries: list[Entry] | None = None) -> list[Finding]:
    return [f for e in (load() if entries is None else entries) for f in audit_entry(e)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Register a study before running it, or audit the record.")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--register", metavar="NAME")
    ap.add_argument("--doc")
    ap.add_argument("--study")
    ap.add_argument("--results", nargs="*", default=[])
    ap.add_argument("--decides-on", default="cv")
    a = ap.parse_args(argv)
    if a.register:
        e = register(a.register, a.doc, a.study, a.results, a.decides_on)
        print(f"registered {e.name} at {e.registered_utc}; commit {REGISTRY.relative_to(C.ROOT)} before running the study")
        return 0
    findings = audit()
    for f in findings:
        print(f"{f.level.upper():5} {f.name}: {f.message}")
    errors = sum(f.level == "error" for f in findings)
    print(f"{len(load())} studies, {errors} errors, {len(findings) - errors} notes")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
