"""The screen-capture deterrents were removed (December 2026, single user): no watermark is drawn; downloads keep their switch."""
import pathlib
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest      # noqa: E402

APP = pathlib.Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))


def test_entry_script_draws_no_watermark_and_no_sign_in(monkeypatch):
    if not (APP.parent / "reports" / "market_hourly.parquet").exists():
        pytest.skip("reports/ not generated")
    for var in ("EMA_AUTH_REQUIRED", "EMA_AUTH_PASSWORD", "EMA_AUTH_USERS", "EMA_AUTH_DISABLED"):
        monkeypatch.delenv(var, raising=False)
    at = AppTest.from_file(str(APP / "dashboard.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.text_input                                              # no password screen
    assert not any("ema-wm" in m.value or "data:image/svg+xml" in m.value for m in at.markdown)


def test_downloads_can_be_switched_off(monkeypatch):
    import theme
    monkeypatch.setenv("EMA_PROTECT_DOWNLOADS", "0")
    assert theme.downloads_allowed() is False
    monkeypatch.setenv("EMA_PROTECT_DOWNLOADS", "true")
    assert theme.downloads_allowed() is True
