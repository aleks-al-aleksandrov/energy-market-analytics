"""Sign-in: hashing, verification, lock-out, and the gate in front of the real entry script."""
import pathlib
import sys

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest      # noqa: E402

APP = pathlib.Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import auth                                   # noqa: E402


@pytest.fixture(autouse=True)
def _sign_in_switched_on(monkeypatch):
    """The sign-in is off by default (single user); these tests cover it once it is switched on."""
    monkeypatch.setenv("EMA_AUTH_REQUIRED", "1")


def test_sign_in_is_off_by_default(monkeypatch):
    monkeypatch.delenv("EMA_AUTH_REQUIRED", raising=False)
    monkeypatch.delenv("EMA_AUTH_DISABLED", raising=False)
    monkeypatch.setattr(auth, "st", type("S", (), {"secrets": {}})())
    assert not auth.enabled()
    monkeypatch.setenv("EMA_AUTH_REQUIRED", "true")
    assert auth.enabled()
    monkeypatch.setenv("EMA_AUTH_DISABLED", "1")                          # local development override still wins
    assert not auth.enabled()


def test_hash_roundtrip_and_salting():
    h1, h2 = auth.make_hash("correct horse battery"), auth.make_hash("correct horse battery")
    assert h1 != h2                                           # random salt
    assert auth.check_password("correct horse battery", h1)
    assert not auth.check_password("correct horse batterY", h1)
    assert not auth.check_password("x", "pbkdf2_sha256$broken")


def test_plain_text_fallback_is_still_constant_time_compare():
    assert auth.check_password("abc", "abc") and not auth.check_password("abd", "abc")


def test_fails_closed_without_configuration(monkeypatch):
    monkeypatch.delenv("EMA_AUTH_PASSWORD", raising=False)
    monkeypatch.delenv("EMA_AUTH_USERS", raising=False)
    monkeypatch.delenv("EMA_AUTH_DISABLED", raising=False)
    monkeypatch.setattr(auth, "_config", lambda: {"password": None, "users": {}})
    assert auth.enabled() and not auth.configured()
    assert not auth.verify("anyone", "anything")


def test_unconfigured_entry_shows_setup_notice_not_the_dashboard(monkeypatch):
    monkeypatch.delenv("EMA_AUTH_PASSWORD", raising=False)
    monkeypatch.delenv("EMA_AUTH_USERS", raising=False)
    monkeypatch.delenv("EMA_AUTH_DISABLED", raising=False)
    monkeypatch.setattr(auth, "_config", lambda: {"password": None, "users": {}})
    at = AppTest.from_file(str(APP / "dashboard.py"), default_timeout=120)
    at.session_state["_pref_theme"], at.session_state["_pref_lang"] = "Dark", "EN"
    at.run()
    assert not at.exception and not at.text_input and any("not configured" in e.value for e in at.error)


def test_user_table_and_unknown_user(monkeypatch):
    cfg = {"password": None, "users": {"alice": auth.make_hash("alice-passphrase")}}
    monkeypatch.setattr(auth, "_config", lambda: cfg)
    assert auth.verify("alice", "alice-passphrase")
    assert not auth.verify("alice", "nope") and not auth.verify("mallory", "alice-passphrase")


def _entry(monkeypatch):
    monkeypatch.setenv("EMA_AUTH_PASSWORD", auth.make_hash("open sesame 42"))
    at = AppTest.from_file(str(APP / "dashboard.py"), default_timeout=120)
    at.session_state["_ui_init"] = True
    at.session_state["ui_lang"], at.session_state["ui_theme"] = "EN", "Dark"
    return at


def test_gate_blocks_until_the_right_password(monkeypatch):
    at = _entry(monkeypatch).run()
    assert not at.exception
    assert len(at.text_input) == 1 and at.text_input[0].label == "Password"       # login screen, no dashboard
    assert not any(h for h in at.markdown if "Tomorrow" in h.value and "hero" in h.value)
    at.text_input[0].set_value("wrong").run()
    at.button[0].click().run()
    assert at.session_state["_auth_fails"] == 1 and "_auth_user" not in at.session_state


def test_lockout_is_shared_across_sessions_and_doubles(monkeypatch):
    """Reloading the page (a new session) must not reset the counter: the lock lives in the server process."""
    monkeypatch.setattr(auth, "_config", lambda: {"password": None, "users": {"alice": "x"}})
    auth._reset_guard()
    t0 = 1_000_000.0
    for i in range(auth.MAX_FAILS):
        auth._record("Alice ", False, now=t0 + i)                  # names are matched case- and space-insensitively
    assert auth.locked_for("alice", now=t0 + 10) > 0
    assert auth.locked_for("bob", now=t0 + 10) == 0                # other accounts stay open
    first = auth.locked_for("alice", now=t0 + auth.MAX_FAILS)
    for i in range(auth.MAX_FAILS):
        auth._record("alice", False, now=t0 + 1000 + i)
    assert auth.locked_for("alice", now=t0 + 1000 + auth.MAX_FAILS) > first      # second lock is longer
    auth._reset_guard()


def test_burst_of_failures_pauses_all_sign_ins(monkeypatch):
    monkeypatch.setattr(auth, "_config", lambda: {"password": None, "users": {"a": "x"}})
    auth._reset_guard()
    for i in range(auth.GLOBAL_MAX_FAILS):
        auth._record(f"user{i}", False, now=2_000_000.0 + i)       # one failure per name: password spraying
    assert auth.locked_for("someone-else", now=2_000_000.0 + auth.GLOBAL_MAX_FAILS) > 0
    auth._reset_guard()


def test_idle_session_is_signed_out(monkeypatch):
    at = _entry(monkeypatch)
    at.session_state["_auth_user"] = "user"
    at.session_state["_auth_at"] = at.session_state["_auth_seen"] = 0.0          # signed in long ago, idle since
    at.run()
    assert not at.exception
    assert "_auth_user" not in at.session_state and len(at.text_input) == 1      # back on the login screen
    assert any("without activity" in i.value for i in at.info)
