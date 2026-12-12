"""F4 ratchet: large modules may not grow, and no new module may pass 450 lines.

Splitting a module is worth it where there is a seam (src/ingest_fuels.py came out of src/ingest.py); elsewhere a cap stops
the growth that made the module large. Lower a cap when a module shrinks; raising one needs a reason in the line.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW_MODULE_MAX = 450

CAPS = {                                        # file -> (max lines, why it is still this long)
    "app/i18n_bg.py": (2100, "a dictionary of translations: long by nature, one line per string"),
    "app/theme.py": (900, "the shared UI kit; split on feat/f4-theme-split, redone once the J21 header (PR #58) is merged"),
    "app/views/6_Battery.py": (500, "a Streamlit page: one script of seven sections sharing the simulated days"),
    "app/views/3_Forecast.py": (460, "a Streamlit page: tomorrow, the back-test explorer, failures, the live record"),
    "src/build_notebooks.py": (460, "notebook cells as strings; not on the forecasting path"),
    "src/ml_plus.py": (420, "the training run; main() is one pass over shared state with no fast test, so it is not "
                            "split unattended"),
}


def _lines(p: Path) -> int:
    return len(p.read_text(encoding="utf-8").splitlines())


def test_no_module_grows_past_its_cap():
    files = [p for d in ("src", "app", "scripts") for p in (ROOT / d).rglob("*.py")]
    too_long = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        cap = CAPS.get(rel, (NEW_MODULE_MAX, ""))[0]
        if (n := _lines(p)) > cap:
            too_long.append(f"{rel}: {n} lines > {cap}")
    assert not too_long, "split the module or, with a reason, raise its cap in tests/test_module_size.py:\n" + "\n".join(too_long)


def test_every_cap_names_a_file_that_exists():
    assert not [f for f in CAPS if not (ROOT / f).exists()]
