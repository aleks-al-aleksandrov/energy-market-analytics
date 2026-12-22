"""pip-audit with dated exceptions:  python scripts/audit_deps.py -r app/requirements.txt   (all arguments go to pip-audit)

A vulnerability can be published before any fixed release exists; then every pull request fails and nobody can act on it.
Such an alert may be listed here, by its own ID, with the reason it cannot hurt this project and the last day it is accepted.
From the next day the audit fails again by itself. Every other alert always fails. Standard library only.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import UTC, date, datetime

# ID: (last day accepted, why it cannot hurt us and what ends it)
EXCEPTIONS: dict[str, tuple[date, str]] = {
    "CVE-2026-137940": (date(2027, 1, 15), "pillow 13.0.0: a crafted image can crash a program that does ImageMath division. Nothing "
                        "here opens images (Streamlit and matplotlib pull it in). No fixed release on 22 Dec 2026"),
    "CVE-2026-92786": (date(2027, 1, 15), "lightgbm up to 4.7.0 (high): a crafted model file can write outside memory during SHAP. Only "
                       "models this pipeline trained are loaded, and src/registry.py checks their SHA-256 against git first. No fixed "
                       "release on 22 Dec 2026. Never load a LightGBM model from anywhere else"),
}


def accepted(today: date) -> list[str]:
    return [vuln for vuln, (last_day, _) in EXCEPTIONS.items() if today <= last_day]


def command(args: list[str], today: date) -> list[str]:
    ignored = [part for vuln in accepted(today) for part in ("--ignore-vuln", vuln)]
    return ["pip-audit", *args, *ignored]


def main() -> int:
    today = datetime.now(UTC).date()
    for vuln, (last_day, why) in EXCEPTIONS.items():
        state = f"accepted until {last_day}" if today <= last_day else f"exception ended on {last_day}: fix it or decide again"
        print(f"::warning::{vuln} {state}. {why}", flush=True)
    return subprocess.run(command(sys.argv[1:], today)).returncode


if __name__ == "__main__":
    sys.exit(main())
