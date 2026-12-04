"""Optional sign-in for the dashboard.

Access control is OFF by default (single user; the host's viewer sign-in keeps the app private). Switch it on with
EMA_AUTH_REQUIRED=1 or `required = true` under [auth]; it then fails closed until credentials are configured. To configure it,
put either a shared password or per-user entries in `.streamlit/secrets.toml` (Streamlit Community Cloud: App settings -> Secrets)
or in environment variables:

    [auth]
    required = true
    password = "pbkdf2_sha256$..."              # one shared password, or
    users = { alice = "pbkdf2_sha256$...", bob = "pbkdf2_sha256$..." }

Create the hash with `python -m src.make_password_hash`. A plain-text value works too but is stored readable, so prefer a hash.
Environment alternative: EMA_AUTH_PASSWORD, or EMA_AUTH_USERS as JSON ({"alice": "<hash>"}).

What this does and does not do: it keeps casual visitors out of the deployed app (salted PBKDF2 hashes, constant-time comparison,
a lock-out after repeated failures that is shared by every session, an idle time-out and a sign-in log). It does not hide files that are in a public repository, and it is not a substitute for
the platform's own access control; for sensitive data use a private repository and the host's viewer allow-list as well.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets as _secrets
import threading
import time

import streamlit as st

log = logging.getLogger("ema.access")
ITERATIONS = 240_000
MAX_FAILS = 5
LOCK_SECONDS = 60


def make_hash(password: str, iterations: int = ITERATIONS) -> str:
    salt = _secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations).hex()
    return f"pbkdf2_sha256${iterations}${salt}${digest}"


def check_password(password: str, stored: str) -> bool:
    """Constant-time check against a pbkdf2 hash (or a plain-text value)."""
    if stored.startswith("pbkdf2_sha256$"):
        try:
            _, it, salt, digest = stored.split("$")
            test = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), int(it)).hex()
        except ValueError:
            return False
        return hmac.compare_digest(test, digest)
    return hmac.compare_digest(password.encode("utf-8"), stored.encode("utf-8"))


def _config() -> dict:
    """{'password': str | None, 'users': {name: stored}}; empty when access control is off."""
    if os.getenv("EMA_AUTH_PASSWORD") or os.getenv("EMA_AUTH_USERS"):
        password = os.getenv("EMA_AUTH_PASSWORD")
        users = {}
        if os.getenv("EMA_AUTH_USERS"):
            try:
                users = dict(json.loads(os.environ["EMA_AUTH_USERS"]))
            except ValueError:
                users = {}
        return {"password": password, "users": users}
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("EMA_AUTH_DISABLED") == "1":
        return {"password": None, "users": {}}
    password, users = None, {}
    try:
        a = st.secrets.get("auth", {})
        password = a.get("password")
        users = dict(a.get("users", {}) or {})
    except Exception:           # no secrets file
        pass
    return {"password": password, "users": users}


def configured() -> bool:
    c = _config()
    return bool(c["password"] or c["users"])


def _required_setting() -> bool:
    raw = os.getenv("EMA_AUTH_REQUIRED")
    if raw is None:
        try:
            raw = st.secrets.get("auth", {}).get("required")
        except Exception:       # no secrets file
            raw = None
    return raw is not None and str(raw).strip().lower() in ("1", "true", "yes", "on")


def enabled() -> bool:
    """The app's own sign-in is OFF unless switched on (EMA_AUTH_REQUIRED=1 or `required = true` under [auth]).
    December 2026: the app has a single user and already sits behind the host's viewer sign-in (Streamlit Community Cloud,
    private app). Once switched on it fails closed: with no credentials configured nobody gets in."""
    return os.getenv("EMA_AUTH_DISABLED") != "1" and _required_setting()


def verify(username: str, password: str) -> bool:
    c = _config()
    if c["users"]:
        stored = c["users"].get((username or "").strip())
        if stored is None:      # still spend the hashing time, so unknown names are not distinguishable by speed
            check_password(password or "", make_hash("x", 1000))
            return False
        return check_password(password or "", str(stored))
    return bool(c["password"]) and check_password(password or "", str(c["password"]))


def user() -> str | None:
    return st.session_state.get("_auth_user")


def logout(reason: str | None = None) -> None:
    ss = st.session_state
    if ss.get("_auth_user"):
        log.warning("signout user=%s reason=%s", ss["_auth_user"], reason or "button")
    for k in ("_auth_user", "_auth_at", "_auth_seen"):
        ss.pop(k, None)
    if reason:
        ss["_auth_notice"] = reason


# ---------------------------------------------------------------------------------------------- shared lock-out
# A lock kept only in the browser session is undone by reloading the page. This one lives in the server process, so every
# session that tries the same account (or the shared password) sees the same counter, and a burst of failures across all
# accounts pauses sign-in for everyone for a short time.
GLOBAL_WINDOW, GLOBAL_MAX_FAILS, GLOBAL_LOCK = 300, 30, 60
MAX_LOCK_SECONDS = 15 * 60
_LOCK = threading.Lock()
_ACCOUNTS: dict[str, dict] = {}          # key -> {"fails": int, "until": float, "locks": int}
_RECENT: list[float] = []                # times of recent failures, all accounts


def _key(username: str) -> str:
    return (username or "").strip().lower() if _config()["users"] else "*"


def locked_for(username: str = "", now: float | None = None) -> float:
    """Seconds until this account (or sign-in as a whole) may be tried again; 0 when it is open."""
    now = time.time() if now is None else now
    with _LOCK:
        a = _ACCOUNTS.get(_key(username), {})
        recent = [t for t in _RECENT if t > now - GLOBAL_WINDOW]
        glob = (recent[-1] + GLOBAL_LOCK - now) if len(recent) >= GLOBAL_MAX_FAILS else 0.0
        return max(0.0, a.get("until", 0.0) - now, glob)


def _record(username: str, ok: bool, now: float | None = None) -> None:
    now = time.time() if now is None else now
    with _LOCK:
        k = _key(username)
        a = _ACCOUNTS.setdefault(k, {"fails": 0, "until": 0.0, "locks": 0})
        if ok:
            a["fails"] = 0
            return
        a["fails"] += 1
        _RECENT.append(now)
        del _RECENT[:-GLOBAL_MAX_FAILS * 2]
        if a["fails"] >= MAX_FAILS:                      # each further lock doubles, up to 15 minutes
            a["until"] = now + min(MAX_LOCK_SECONDS, LOCK_SECONDS * 2 ** a["locks"])
            a["locks"] += 1
            a["fails"] = 0


def _reset_guard() -> None:
    """Tests only."""
    with _LOCK:
        _ACCOUNTS.clear()
        _RECENT.clear()


# ---------------------------------------------------------------------------------------------- session lifetime
def _minutes(env: str, default: float) -> float:
    try:
        return float(os.getenv(env, default))
    except ValueError:
        return default


def session_expired(now: float | None = None) -> str | None:
    """Reason to sign the visitor out, or None. Idle limit EMA_SESSION_IDLE_MIN (default 30), absolute EMA_SESSION_MAX_H (12)."""
    ss, now = st.session_state, (time.time() if now is None else now)
    idle, max_age = 60 * _minutes("EMA_SESSION_IDLE_MIN", 30), 3600 * _minutes("EMA_SESSION_MAX_H", 12)
    if now - ss.get("_auth_seen", now) > idle:
        return f"Signed out after {int(idle // 60)} minutes without activity."
    if now - ss.get("_auth_at", now) > max_age:
        return f"Signed out: sessions last at most {int(max_age // 3600)} hours."
    return None


def gate(render_login) -> None:
    """Call before the app runs. Shows `render_login(attempt)` and stops the script until the visitor has signed in."""
    if not enabled():
        return
    ss = st.session_state
    now = time.time()
    if user():
        reason = session_expired(now)
        if reason is None:
            ss["_auth_seen"] = now
            return
        logout(reason)
    locked = max(0.0, ss.get("_auth_lock", 0.0) - now, locked_for("", now) if not _config()["users"] else 0.0)

    def attempt(username: str, password: str) -> str | None:
        """Returns an error message, or None on success."""
        wait = max(locked, locked_for(username))
        if wait > 0:
            return f"Too many attempts. Try again in {int(wait) + 1} s."
        name = (username or "").strip() or "user"
        if verify(username, password):
            _record(username, True)
            ss["_auth_user"], ss["_auth_fails"] = name, 0
            ss["_auth_at"] = ss["_auth_seen"] = time.time()
            log.warning("signin ok user=%s", name)
            return None
        _record(username, False)
        log.warning("signin failed user=%s", name[:40])
        ss["_auth_fails"] = ss.get("_auth_fails", 0) + 1
        time.sleep(min(2.0, 0.4 * ss["_auth_fails"]))               # slows down guessing
        if ss["_auth_fails"] >= MAX_FAILS:
            ss["_auth_lock"], ss["_auth_fails"] = time.time() + LOCK_SECONDS, 0
        return "Incorrect username or password."

    if not configured():
        render_login(None, False, 0.0)
    else:
        render_login(attempt, bool(_config()["users"]), locked)
    st.stop()
