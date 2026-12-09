"""Bulgarian coverage (ADR-0003 #10): every page rendered in Bulgarian leaves no English text untranslated.

English stays the key (as with gettext): a page author writes English, and i18n records every string it could not
translate. This renders each page in BG and fails with the list of misses, so a new English string cannot ship without
its Bulgarian line in app/i18n_bg.py. Model Lab draws only its open tab, so it is rendered once per tab.
"""
import pathlib
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = pathlib.Path(__file__).resolve().parents[1] / "app"
# language-neutral strings that pass through tr(): chart hover templates, the brand mark, model feature names
NEUTRAL = ("%{", "class='brand'")
PAGES = [APP / "home.py", APP / "overview.py", *sorted((APP / "views").glob("*.py"))]
sys.path.insert(0, str(APP))
from model_lab import KEY as LAB_KEY  # noqa: E402
from model_lab import TABS as LAB_TABS  # noqa: E402

LAB = APP / "views" / "5_Model_Lab.py"
RUNS = [(p, None) for p in PAGES if p != LAB] + [(LAB, t) for t in LAB_TABS]   # a tab is opened by its English label


def test_every_page_is_fully_translated():
    if not (APP.parent / "reports" / "market_hourly.parquet").exists():
        pytest.skip("reports/ not generated")
    import i18n
    i18n._MISSES.clear()
    for page, tab in RUNS:
        at = AppTest.from_file(str(page), default_timeout=180)
        at.session_state["_ui_init"] = True
        at.session_state["ui_lang"], at.session_state["ui_theme"] = "BG", "Light"
        if tab:
            at.session_state[LAB_KEY] = tab
        at.run()
        assert not at.exception, (page.name, tab, [e.value for e in at.exception])
    missing = [m for m in i18n.misses() if not any(n in m for n in NEUTRAL)]
    assert not missing, f"{len(missing)} strings without a Bulgarian line (add them to app/i18n_bg.py):\n" + "\n".join(missing[:40])
