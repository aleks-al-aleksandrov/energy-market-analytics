"""Walk-forward cache (ADR-0003 #26): a study re-run with nothing changed reads its forecasts instead of refitting.

    from src.wfcache import cached_walk_forward
    p = cached_walk_forward(f, lambda: make_lgbm(params), feats, months, name="lgbm", params=params)

The key covers everything that decides the result: the name and parameters given, the feature list, the months, the
data (a hash of the feature, target and delivery-day columns) and the code that fits and splits (src/models.py and
src/evaluate.py). A change to any of them is a new key, so a stale forecast is never returned. The cache lives in
data/processed/wf_cache/ (git-ignored); delete the folder to clear it. EMA_WF_CACHE=0 turns it off.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from src import config as C
from src.features import TARGET

log = logging.getLogger("wfcache")
DIR = C.DATA_PROCESSED / "wf_cache"
CODE = (C.ROOT / "src" / "models.py", C.ROOT / "src" / "evaluate.py")


def data_digest(f: pd.DataFrame, columns: list[str]) -> str:
    h = pd.util.hash_pandas_object(f[columns], index=True).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()[:16]


def key(name: str, params: dict[str, Any] | None, features: list[str], months: list[pd.Period], f: pd.DataFrame,
        target: str = TARGET, extra: dict[str, Any] | None = None) -> str:
    code = hashlib.sha256(b"".join(p.read_bytes() for p in CODE if p.exists())).hexdigest()[:16]
    spec = {"name": name, "params": params or {}, "features": features, "months": [str(m) for m in months], "target": target,
            "extra": extra or {}, "code": code,
            "data": data_digest(f, sorted(set(features) | {target, "delivery_day"}))}
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:20]


def cached_walk_forward(f: pd.DataFrame, make_model: Callable[[], Any], features: list[str], months: list[pd.Period],
                        name: str, params: dict[str, Any] | None = None, cache_dir: Path | None = None,
                        **kwargs: Any) -> pd.Series:
    """evaluate.walk_forward, read from the cache when the same inputs were run before."""
    from src.evaluate import walk_forward
    if os.environ.get("EMA_WF_CACHE") == "0":
        return walk_forward(f, make_model, features, months, **kwargs)
    k = key(name, params, features, months, f, kwargs.get("target", TARGET), {k: v for k, v in kwargs.items() if k != "target"})
    path = (cache_dir or DIR) / f"{name}-{k}.parquet"
    if path.exists():
        s = pd.read_parquet(path)["prediction"]
        log.info("walk-forward %s read from cache (%d rows)", name, len(s))
        return s
    s = walk_forward(f, make_model, features, months, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    s.rename("prediction").to_frame().to_parquet(path)
    return s
