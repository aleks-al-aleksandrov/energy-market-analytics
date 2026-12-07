"""Model registry (ADR-0003 #5, #22): every pickle the pipeline loads is one it wrote, in a format this code can read.

    registry.save(obj, path, note=...)        atomic joblib dump; its SHA-256 goes into reports/state_checksums.json
    registry.load(path)                       refuses a file whose SHA-256 is not recorded there (IntegrityError)
    registry.save_bundle(bundle, schema=...)  the forecast bundle, with metadata (schema, libraries, training cut-off, commit)
    registry.load_bundle()                    load + compatibility check (IncompatibleModel)
    registry.upgrade(bundle, f)               the declared upgrades from the bundle's schema to SCHEMA, then saved

Why checksums: joblib files are pickles, and loading a pickle runs code. Models are restored from the Actions cache or the
pipeline-state release; the checksums file lives in git, and the daily workflow commits it before either store is written.
The last KEEP hashes of a file stay valid, because the cache can hold an older snapshot than the release.

First use: a file with no recorded hash at all is trusted once and recorded with `first_use` (the switch from the unverified
state before ADR-0003); from then on an unknown hash is refused. A local file is trusted only deliberately:
    python -m src.registry --trust models/final_models.joblib
    python -m src.registry --verify            # check every models/*.joblib, trust nothing (exit 1 on a problem)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import subprocess
from collections.abc import Callable, Iterable
from importlib import metadata as _md
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src import clock
from src import config as C
from src.settings import SETTINGS

log = logging.getLogger("registry")
BUNDLE = C.MODELS_DIR / "final_models.joblib"
CHECKSUMS = C.REPORTS / "state_checksums.json"
KEEP = SETTINGS.run.keep_model_hashes     # recorded hashes kept per file
SCHEMA = 4                      # 1: no metadata, spike model may be class-weighted; 2: metadata + unweighted spike model;
                                # 3: trained on wind/solar estimated from the weather forecast (src/res_proxy.py);
                                # 4: a 50 % quantile model that centres the band on the forecast (docs/experiments/2026-12-band-recentre.md)
LIBRARIES = ("lightgbm", "scikit-learn", "numpy", "pandas", "joblib")
REQUIRED_PARTS = ("models", "features", "trained_until")
REQUIRED_MODELS = ("point", "q10", "q90", "spike")
SAVED: list[str] = []           # files this process wrote (the workflow re-caches models/ when it is not empty)


class IntegrityError(RuntimeError):
    """A model file's SHA-256 is not one this pipeline recorded."""


class IncompatibleModel(RuntimeError):
    """The bundle cannot be used by this code: a newer schema, missing parts, or features the code no longer builds."""


# ------------------------------------------------------------------------------------------------------------ checksums
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key(path: Path) -> str:
    """The name a file is recorded under: its path relative to the data home (the same on the runner and in a test)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(C.HOME).as_posix()
    except ValueError:
        return p.as_posix()


def recorded() -> dict[str, list[dict[str, Any]]]:
    if not CHECKSUMS.exists():
        return {}
    files: dict[str, list[dict[str, Any]]] = json.loads(CHECKSUMS.read_text(encoding="utf-8")).get("files", {})
    return files


def _write(files: dict[str, list[dict[str, Any]]]) -> None:
    doc = {"about": "SHA-256 of every model file the pipeline wrote (src/registry.py, ADR-0003); a file is loaded only if its "
                    "hash is listed here", "files": files}
    CHECKSUMS.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record(path: Path, note: str = "", first_use: bool = False, digest: str | None = None) -> str:
    """Add `path`'s current hash (newest first, KEEP kept)."""
    digest = digest or sha256(path)
    files = recorded()
    k = key(path)
    entry: dict[str, Any] = {"sha256": digest, "bytes": Path(path).stat().st_size,
                             "recorded_utc": clock.now().isoformat(timespec="seconds"), "note": note}
    if first_use:
        entry["first_use"] = True
    files[k] = [entry] + [e for e in files.get(k, []) if e.get("sha256") != digest][: KEEP - 1]
    _write(files)
    return digest


def check_digest(path: Path, digest: str, first_use_ok: bool = True) -> None:
    entries = recorded().get(key(path))
    if not entries:
        if not first_use_ok:
            raise IntegrityError(f"{key(path)} has no recorded checksum")
        log.warning("%s has no recorded checksum: trusted on first use and recorded", key(path))
        record(path, note="first use", first_use=True, digest=digest)
        return
    if digest not in {e.get("sha256") for e in entries}:
        raise IntegrityError(f"{key(path)}: SHA-256 {digest[:12]}... is not among the {len(entries)} recorded in "
                             f"{CHECKSUMS.name}; not loaded")


def verify(path: Path, first_use_ok: bool = True) -> str:
    digest = sha256(path)
    check_digest(path, digest, first_use_ok)
    return digest


# ---------------------------------------------------------------------------------------------------------- save / load
def save(obj: Any, path: Path, note: str = "") -> str:
    """Atomic joblib dump, then record the hash. Returns the hash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)
    SAVED.append(key(path))
    return record(path, note=note)


def load(path: Path, first_use_ok: bool = True) -> Any:
    """Load a pickle only if its hash is recorded. The bytes are hashed and unpickled from the same read."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{key(path)} missing")
    data = path.read_bytes()
    check_digest(path, sha256_bytes(data), first_use_ok)
    return joblib.load(io.BytesIO(data))


# --------------------------------------------------------------------------------------------------------------- bundle
def versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for lib in LIBRARIES:
        try:
            out[lib] = _md.version(lib)
        except _md.PackageNotFoundError:
            out[lib] = ""
    return out


def _commit() -> str:
    sha = os.environ.get("GITHUB_SHA", "")
    if sha:
        return sha[:12]
    try:
        r = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=C.ROOT, capture_output=True, text=True, timeout=5)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def schema(bundle: dict[str, Any]) -> int:
    return int(bundle.get("meta", {}).get("schema", 1))


def features_digest(features: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(features).encode()).hexdigest()[:16]


def save_bundle(bundle: dict[str, Any], path: Path | None = None, schema_version: int | None = None, note: str = "") -> str:
    """Save the forecast bundle with its metadata. A fresh retrain passes schema_version=SCHEMA; otherwise the bundle keeps
    the schema it has (stamping a newer one would skip an upgrade)."""
    feats = list(bundle["features"])
    meta = dict(bundle.get("meta", {}))
    meta.update({"schema": schema_version if schema_version is not None else schema(bundle),
                 "trained_until": str(bundle.get("trained_until", "")), "saved_utc": clock.now().isoformat(timespec="seconds"),
                 "commit": _commit(), "libraries": versions(), "n_features": len(feats), "features_sha256": features_digest(feats)})
    bundle["meta"] = meta
    return save(bundle, path or BUNDLE, note=note or f"forecast bundle, trained until {meta['trained_until']}")


def _minor(v: str) -> str:
    return ".".join(v.split(".")[:2])


def check(bundle: Any) -> list[str]:
    """Raise IncompatibleModel for a bundle this code cannot use; return warnings for one it can."""
    if not isinstance(bundle, dict):
        raise IncompatibleModel("not a forecast bundle")
    missing = [k for k in REQUIRED_PARTS if k not in bundle]
    if missing:
        raise IncompatibleModel(f"bundle lacks {missing}")
    lacking = [k for k in REQUIRED_MODELS if k not in bundle["models"]]
    if lacking:
        raise IncompatibleModel(f"bundle lacks the models {lacking}")
    s = schema(bundle)
    if s > SCHEMA:
        raise IncompatibleModel(f"bundle schema {s} is newer than this code's {SCHEMA}: deploy the matching code or retrain")
    warnings = [f"schema {s} < {SCHEMA}: upgrade pending"] if s < SCHEMA else []
    now = versions()
    for lib, v in bundle.get("meta", {}).get("libraries", {}).items():
        if v and now.get(lib) and _minor(v) != _minor(now[lib]):
            warnings.append(f"{lib} {v} when saved, {now[lib]} now")
    return warnings


def check_features(bundle: dict[str, Any], columns: Iterable[str]) -> None:
    have = set(columns)
    missing = [c for c in bundle["features"] if c not in have]
    if missing:
        raise IncompatibleModel(f"{len(missing)} model features are no longer built: {missing[:5]}")


def load_bundle(path: Path | None = None) -> dict[str, Any]:
    bundle = load(path or BUNDLE)
    for w in check(bundle):
        log.warning("model bundle: %s", w)
    out: dict[str, Any] = bundle
    return out


# ------------------------------------------------------------------------------------------------------------- upgrades
def _spike_unweighted(bundle: dict[str, Any], f: pd.DataFrame) -> None:
    """1 -> 2: spike model without class weights (docs/experiments/2026-12-spike-calibration.md), refit on the bundle's rows."""
    if getattr(bundle["models"]["spike"], "class_weight", None) == "balanced":
        from src.ml_plus import fit_spike_model
        rows = f["delivery_day"] <= pd.Timestamp(bundle["trained_until"])
        bundle["models"]["spike"], bundle["spike_excess_threshold_eur"] = fit_spike_model(f[rows], bundle["features"])


def _refit_estimated_res(bundle: dict[str, Any], f: pd.DataFrame) -> None:
    """2 -> 3: every model refit on the bundle's rows of the production frame, where wind/solar are estimated from the
    weather forecast (docs/experiments/2026-12-live-res-forecast.md); the ensemble's member log is seeded again with them."""
    import copy

    from src.features import TARGET
    models = bundle["models"]
    refit = [k for k, m in models.items() if k != "spike" and hasattr(m, "fit")]
    if not refit and not hasattr(models.get("spike"), "fit"):
        return                                  # nothing fitted to refit (a bundle stub)
    rows = (f["delivery_day"] <= pd.Timestamp(bundle["trained_until"])) & f[TARGET].notna()
    X, y = f.loc[rows, bundle["features"]], f.loc[rows, TARGET]
    for k in refit:
        models[k] = copy.deepcopy(models[k]).fit(X, y)
        log.info("refit %s on estimated wind/solar (%d rows)", k, len(X))
    if hasattr(models.get("spike"), "fit"):
        from src.ml_plus import fit_spike_model
        models["spike"], bundle["spike_excess_threshold_eur"] = fit_spike_model(f[rows], bundle["features"])
    if "ridge" in refit:
        from src import ensemble
        from src.ml_plus import _lgbm_params
        ensemble.seed_member_log(f, bundle["features"], _lgbm_params())


def _add_q50(bundle: dict[str, Any], f: pd.DataFrame) -> None:
    """3 -> 4: a 50 % quantile model trained like q10 / q90 on the bundle's rows; the raw band is moved by
    (forecast - q50) so it sits around the ensemble forecast (docs/experiments/2026-12-band-recentre.md)."""
    from src.features import TARGET
    from src.ml_plus import make_q50
    models = bundle["models"]
    if not hasattr(models.get("q10"), "fit"):
        return                                  # a bundle stub: nothing to train alongside
    rows = (f["delivery_day"] <= pd.Timestamp(bundle["trained_until"])) & f[TARGET].notna()
    models["q50"] = make_q50(models["q10"]).fit(f.loc[rows, bundle["features"]], f.loc[rows, TARGET])
    log.info("fitted q50 (%d rows)", int(rows.sum()))


# schema s -> s + 1: (what it does, function(bundle, features) changing the bundle in place)
UPGRADES: dict[int, tuple[str, Callable[[dict[str, Any], pd.DataFrame], None]]] = {
    1: ("spike model without class weights", _spike_unweighted),
    2: ("refit on wind/solar estimated from the weather forecast", _refit_estimated_res),
    3: ("50 % quantile model that centres the band on the forecast", _add_q50),
}


def needs_upgrade(bundle: dict[str, Any]) -> bool:
    return schema(bundle) < SCHEMA


def upgrade(bundle: dict[str, Any], f: pd.DataFrame, path: Path | None = None) -> dict[str, Any]:
    """Apply the declared upgrades in order to a copy and save it; if one fails, the original bundle is untouched."""
    new = {**bundle, "models": dict(bundle["models"]), "meta": dict(bundle.get("meta", {}))}
    done = list(new["meta"].get("upgrades", []))
    for s in range(schema(bundle), SCHEMA):
        what, fn = UPGRADES[s]
        fn(new, f)
        done.append(f"{s}->{s + 1} {clock.now():%Y-%m-%d}: {what}")
        log.info("model bundle upgraded %d -> %d: %s", s, s + 1, what)
    new["meta"]["upgrades"] = done
    save_bundle(new, path, schema_version=SCHEMA, note=f"upgraded to schema {SCHEMA}")
    return new


# ------------------------------------------------------------------------------------------------------------------ cli
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else "")
    ap.add_argument("--verify", action="store_true", help="check every models/*.joblib against the recorded checksums")
    ap.add_argument("--trust", metavar="PATH", help="record PATH's checksum: a deliberate step for a file the pipeline did not write")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if a.trust:
        print(f"recorded {key(Path(a.trust))}: {record(Path(a.trust), note='trusted by hand')[:12]}...")
        return 0
    bad = 0
    for p in sorted(C.MODELS_DIR.glob("*.joblib")):
        try:
            verify(p, first_use_ok=False)
            print(f"ok       {key(p)}")
        except IntegrityError as exc:
            bad += 1
            print(f"REFUSED  {exc}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
