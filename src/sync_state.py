"""Bring the daily runner's state to this machine (ADR-0003 #8):  python -m src.sync_state [--parts data models warehouse]

The workflow keeps raw data and models as assets of the `pipeline-state` pre-release (and the DuckDB warehouse next to
them). A local checkout otherwise drifts: an old raw cache and a model bundle trained weeks ago make local re-runs disagree
with the published numbers. This downloads the assets with the GitHub CLI (`gh`, signed in as you), unpacks them into the
data home and then checks every model file against reports/state_checksums.json, so run `git pull` first.

Nothing is trusted on first use here: a model whose hash git does not list is reported (exit 1) and stays unloadable.
--dry-run lists what would be downloaded.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from src import config as C
from src import registry

log = logging.getLogger("sync_state")
RELEASE = "pipeline-state"
ASSETS = {"data": "data.tar.gz", "models": "models.tar.gz", "warehouse": "warehouse.duckdb"}


def _gh(*args: str) -> None:
    if shutil.which("gh") is None:
        raise SystemExit("the GitHub CLI (gh) is needed: https://cli.github.com, then `gh auth login`")
    subprocess.run(["gh", *args], check=True, cwd=C.ROOT)


def unpack(archive: Path, dest: Path) -> list[str]:
    """Extract a state archive; only regular files and folders under dest are accepted (no links, no absolute paths)."""
    names = []
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if not (m.isfile() or m.isdir()) or not target.is_relative_to(dest.resolve()):
                raise ValueError(f"refusing archive member {m.name!r}")
            names.append(m.name)
        tar.extractall(dest, filter="data")
    return names


def sync(parts: list[str], dry_run: bool = False) -> int:
    if dry_run:
        for p in parts:
            print(f"would download {ASSETS[p]} from the {RELEASE} release into {C.HOME}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        for p in parts:
            _gh("release", "download", RELEASE, "-p", ASSETS[p], "-D", tmp, "--clobber")
            got = Path(tmp) / ASSETS[p]
            if p == "warehouse":
                shutil.copy2(got, C.DATA_PROCESSED / ASSETS[p])
            else:
                log.info("%s: %d entries unpacked", p, len(unpack(got, C.HOME)))
    bad = 0
    if "models" in parts:
        for f in sorted(C.MODELS_DIR.glob("*.joblib")):
            try:
                registry.verify(f, first_use_ok=False)
                print(f"verified {registry.key(f)}")
            except registry.IntegrityError as exc:
                bad += 1
                print(f"NOT VERIFIED {exc} (git pull, then sync again)")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download the daily runner's raw data, models and warehouse.")
    ap.add_argument("--parts", nargs="+", choices=sorted(ASSETS), default=["data", "models"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return sync(a.parts, a.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
