"""Headless smoke test: every dashboard page must run against the committed reports/ without raising,
in English/dark and in Bulgarian/light (the two configurations that differ in every code path that renders text or colour).
Model Lab draws only its open tab, so it runs once per tab."""
import pathlib
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = pathlib.Path(__file__).resolve().parents[1] / "app"
PAGES = [APP / "home.py", APP / "overview.py", *sorted((APP / "views").glob("*.py"))]
CONFIGS = [("EN", "Dark"), ("BG", "Light")]
sys.path.insert(0, str(APP))
from model_lab import KEY as LAB_KEY  # noqa: E402
from model_lab import TABS as LAB_TABS  # noqa: E402

LAB = APP / "views" / "5_Model_Lab.py"
RUNS = [(p, None) for p in PAGES if p != LAB] + [(LAB, t) for t in LAB_TABS]   # a tab is opened by its English label


@pytest.mark.parametrize("lang,theme", CONFIGS, ids=lambda v: v)
@pytest.mark.parametrize("page,tab", RUNS, ids=[p.name + (f"-{t}" if t else "") for p, t in RUNS])
def test_page_runs_without_exception(page, tab, lang, theme):
    if not (APP.parent / "reports" / "market_hourly.parquet").exists():
        pytest.skip("reports/ not generated (run python -m src.run_all --plus)")
    at = AppTest.from_file(str(page), default_timeout=180)
    at.session_state["_ui_init"] = True
    at.session_state["ui_lang"], at.session_state["ui_theme"] = lang, theme
    if tab:
        at.session_state[LAB_KEY] = tab
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if tab:                                   # the tab asked for is the one open, under its label in the session's language
        from i18n_bg import BG
        assert at.session_state[LAB_KEY] == (tab if lang == "EN" else BG[tab])
