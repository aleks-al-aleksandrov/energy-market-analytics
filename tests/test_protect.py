"""Screen-capture deterrents: the watermark carries who/when/session, the viewer's name is escaped, print and blur rules are present."""
import pathlib
import sys
from datetime import datetime
from urllib.parse import unquote

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest      # noqa: E402

APP = pathlib.Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import protect                                # noqa: E402


def test_label_has_user_time_and_tag():
    t = protect.label("alice", "a1b2c3", datetime(2026, 12, 2, 14, 5, tzinfo=protect.TZ))
    assert t == "alice · 02 Dec 2026 14:05 · #a1b2c3"
    assert protect.label(None, "x", datetime(2026, 1, 1, tzinfo=protect.TZ)).startswith("local · ")


def test_watermark_escapes_the_viewer_name():
    svg = unquote(protect.watermark_svg('<script>"x"</script>', "dark"))
    assert "<script>" not in svg and "&lt;script&gt;" in svg


def test_css_blocks_print_and_toggles_blur():
    on, off = protect.css("u", "light", True), protect.css("u", "light", False)
    for c in (on, off):
        assert "@media print" in c and 'id="ema-wm"' in c and "pointer-events:none" in c and "data:image/svg+xml" in c
    assert "ema-unfocused" in on and "ema-unfocused" not in off


def test_blur_setting_from_environment(monkeypatch):
    monkeypatch.setenv("EMA_PROTECT_BLUR", "false")
    assert protect._setting("blur_on_unfocus", "EMA_PROTECT_BLUR", True) is False
    monkeypatch.setenv("EMA_PROTECT_BLUR", "1")
    assert protect._setting("blur_on_unfocus", "EMA_PROTECT_BLUR", False) is True


def test_entry_script_applies_watermark_after_sign_in(monkeypatch):
    if not (APP.parent / "reports" / "market_hourly.parquet").exists():
        pytest.skip("reports/ not generated")
    monkeypatch.setenv("EMA_AUTH_DISABLED", "1")
    at = AppTest.from_file(str(APP / "dashboard.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["_protect_tag"]) == 6
    assert any("ema-wm" in m.value for m in at.markdown)


def test_downloads_can_be_switched_off(monkeypatch):
    import theme
    monkeypatch.setenv("EMA_PROTECT_DOWNLOADS", "0")
    assert theme.downloads_allowed() is False
    monkeypatch.setenv("EMA_PROTECT_DOWNLOADS", "true")
    assert theme.downloads_allowed() is True
