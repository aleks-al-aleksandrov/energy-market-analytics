"""Optional screen-capture deterrents: a per-viewer watermark, no printing or copying, and a blur when the window loses focus.

What this can and cannot do: a web page cannot stop the operating system, a screen recorder or a phone camera from
capturing the screen. These measures make a capture less useful and traceable to the viewer (the watermark carries
the signed-in name, the time and a session tag that is also written to the server log); they do not make it impossible.

All of them are OFF by default (December 2026: they got in the way of reading and sharing the app). Every sign-in still writes
an access line with a session tag to the server log.

Settings (Streamlit secrets `[protect]` or environment variables):
    watermark / EMA_PROTECT_WATERMARK = true | false    faint per-viewer watermark over every page (default false)
    copy_guard / EMA_PROTECT_COPY = true | false        block printing, copying and the right-click menu (default false)
    blur_on_unfocus / EMA_PROTECT_BLUR = true | false   blur the page while the browser window is not focused (default false;
                                                        it also blurs your own screen share whenever another window has focus)
    downloads / EMA_PROTECT_DOWNLOADS = true | false    show the "Download CSV" buttons (default true; false keeps the data on screen)
"""
from __future__ import annotations

import html
import logging
import os
import secrets as _secrets
from datetime import datetime
from urllib.parse import quote
from zoneinfo import ZoneInfo

import streamlit as st

TZ = ZoneInfo("Europe/Sofia")
log = logging.getLogger("ema.access")

_FALSE = {"0", "false", "no", "off"}


def setting(key: str, env: str, default: bool) -> bool:
    raw = os.getenv(env)
    if raw is None:
        try:
            raw = st.secrets.get("protect", {}).get(key)
        except Exception:                                    # no secrets file locally
            raw = None
    if raw is None:
        return default
    return str(raw).strip().lower() not in _FALSE


_setting = setting                     # earlier name, kept for callers and tests


def session_tag() -> str:
    """A short random tag for this browser session, logged once so a leaked capture can be matched to a sign-in."""
    ss = st.session_state
    if "_protect_tag" not in ss:
        ss["_protect_tag"] = _secrets.token_hex(3)
        who = ss.get("_auth_user") or "local"
        log.warning("access user=%s tag=%s at=%s", who, ss["_protect_tag"], datetime.now(TZ).isoformat(timespec="seconds"))
    return ss["_protect_tag"]


def label(user: str | None, tag: str, now: datetime | None = None) -> str:
    now = now or datetime.now(TZ)
    return f"{user or 'local'} · {now:%d %b %Y %H:%M} · #{tag}"


def watermark_svg(text: str, mode: str) -> str:
    """One tile of the watermark as a CSS url(): the label twice, rotated, faint enough to read through."""
    fill = "rgba(255,255,255,0.075)" if mode == "dark" else "rgba(0,0,0,0.075)"
    t = html.escape(text, quote=True)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="420" height="240">'
           f'<g transform="rotate(-24 210 120)" font-family="Inter,Arial,sans-serif" font-size="15" font-weight="600" fill="{fill}">'
           f'<text x="10" y="90">{t}</text><text x="120" y="210">{t}</text></g></svg>')
    return f'url("data:image/svg+xml,{quote(svg)}")'


def css(text: str, mode: str, blur: bool, watermark: bool = True, copy_guard: bool = True) -> str:
    blur_rule = ('html.ema-unfocused [data-testid="stApp"]{filter:blur(18px) !important;transition:filter .08s}'
                 'html.ema-unfocused body::after{content:"Content hidden while this window is not in focus";position:fixed;inset:0;'
                 'display:flex;align-items:center;justify-content:center;font:600 18px Inter,Arial,sans-serif;color:#d9a441;z-index:2147483647}'
                 if blur else "")
    wm_rule = (f'[data-testid="stApp"]::after{{content:"";position:fixed;inset:0;pointer-events:none;z-index:999990;'
               f'background-image:{watermark_svg(text, mode)};background-repeat:repeat}}' if watermark else "")
    guard_rule = ('[data-testid="stApp"]{-webkit-user-select:none;user-select:none}'
                  '[data-testid="stApp"] input,[data-testid="stApp"] textarea{-webkit-user-select:text;user-select:text}'
                  '@media print{html,body{background:#fff !important}body>*{display:none !important}'
                  'body::before{content:"Printing is disabled for this app.";display:block;padding:40px;font:600 20px Arial,sans-serif;color:#000}}'
                  if copy_guard else "")
    return (
        "<style>"
        f"{wm_rule}"
        'div[data-testid="stElementContainer"]:has(#ema-wm),div[data-testid="stElementContainer"]:has(#ema-protect){display:none !important}'
        f"{guard_rule}{blur_rule}"
        '</style><span id="ema-wm"></span>'
    )


# Installed once per page load; reruns re-send it but the flag keeps a single set of listeners.
JS = """
<div id="ema-protect"></div>
<script>
(function () {
  if (window.__emaProtect) { window.__emaProtect.blur = %(blur)s; window.__emaProtect.guard = %(guard)s; return; }
  const P = window.__emaProtect = { blur: %(blur)s, guard: %(guard)s };
  const root = document.documentElement;
  const editable = (el) => el && (el.isContentEditable || /^(INPUT|TEXTAREA)$/.test(el.tagName));
  document.addEventListener("contextmenu", (e) => { if (P.guard) e.preventDefault(); }, true);
  ["copy", "cut", "dragstart"].forEach((t) => document.addEventListener(t, (e) => { if (P.guard && !editable(e.target)) e.preventDefault(); }, true));
  document.addEventListener("keydown", (e) => {
    const k = (e.key || "").toLowerCase();
    if (P.guard && (e.ctrlKey || e.metaKey) && (k === "p" || k === "s")) { e.preventDefault(); e.stopPropagation(); }
  }, true);
  document.addEventListener("keyup", (e) => {
    if (P.guard && e.key === "PrintScreen") {
      try { navigator.clipboard.writeText(" "); } catch (err) {}
      root.classList.add("ema-unfocused"); setTimeout(() => { if (document.hasFocus()) root.classList.remove("ema-unfocused"); }, 1200);
    }
  }, true);
  const hide = () => {
    if (!P.blur) return;
    // focus moving into one of the page's own frames is not leaving the page
    setTimeout(() => { if (!document.hasFocus() && !(document.activeElement && document.activeElement.tagName === "IFRAME")) root.classList.add("ema-unfocused"); }, 0);
  };
  const show = () => root.classList.remove("ema-unfocused");
  window.addEventListener("blur", hide);
  window.addEventListener("focus", show);
  document.addEventListener("visibilitychange", () => { document.hidden ? hide() : show(); });
  window.addEventListener("beforeprint", () => { if (P.guard) root.classList.add("ema-unfocused"); });
  window.addEventListener("afterprint", show);
})();
</script>
"""


def apply(mode: str) -> None:
    """Call once per run, after the sign-in gate, before the page renders. Every deterrent is opt-in (see the module docstring)."""
    blur = setting("blur_on_unfocus", "EMA_PROTECT_BLUR", False)
    watermark = setting("watermark", "EMA_PROTECT_WATERMARK", False)
    guard = setting("copy_guard", "EMA_PROTECT_COPY", False)
    text = label(st.session_state.get("_auth_user"), session_tag())     # the access log line is written either way
    if not (blur or watermark or guard):
        return
    st.markdown(css(text, mode, blur, watermark, guard), unsafe_allow_html=True)
    st.html(JS % {"blur": "true" if blur else "false", "guard": "true" if guard else "false"}, unsafe_allow_javascript=True)
