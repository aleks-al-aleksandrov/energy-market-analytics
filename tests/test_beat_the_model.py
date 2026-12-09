"""J20: Beat the Model is played with two block sliders (charge, sell) and a sit-out toggle."""
import pathlib
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = pathlib.Path(__file__).resolve().parents[1] / "app"
PAGE = APP / "views" / "8_Beat_the_Model.py"
sys.path.insert(0, str(APP))


@pytest.fixture
def at():
    if not (APP.parent / "reports" / "predictions.csv").exists():
        pytest.skip("reports/ not generated")
    a = AppTest.from_file(str(PAGE), default_timeout=180)
    a.session_state["_ui_init"] = True
    a.session_state["ui_lang"], a.session_state["ui_theme"] = "EN", "Light"
    a.run()
    assert not a.exception
    return a


def _lock(at):
    return next(b for b in at.button if b.label == "Lock in my plan")


def test_a_round_with_the_default_blocks_is_settled(at):
    assert [s.label for s in at.select_slider][:2] == ["Charge: buy 1 MW for two hours", "Sell: two hours, later in the day"]
    assert not _lock(at).disabled
    _lock(at).click().run()
    assert not at.exception
    assert any("Your plan: charge" in m.value for m in at.markdown)


def test_selling_before_the_charge_block_cannot_be_locked(at):
    at.select_slider[0].set_value(20)
    at.select_slider[1].set_value(5)
    at.run()
    assert _lock(at).disabled
    assert any("Selling must start after the charge block ends." in c.value for c in at.caption)


def test_sitting_out_disables_both_sliders(at):
    at.toggle[0].set_value(True).run()
    assert at.select_slider[0].disabled and at.select_slider[1].disabled and not _lock(at).disabled
