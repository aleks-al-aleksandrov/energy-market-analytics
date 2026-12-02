"""Keep API keys out of every log line.

A failed ENTSO-E request raises an HTTPError whose text is the full request URL, and that URL carries the API key as
`securityToken=...`; logging the exception printed the key. `install()` replaces the log-record factory so every record,
from this project or from a library, is redacted before any handler formats it. Installed on `import src`.
"""
from __future__ import annotations

import logging
import os
import re

SECRET_ENV = ("ENTSOE_API_KEY", "OILPRICE_API_KEY")
_PATTERNS = [
    re.compile(r"(?i)((?:securityToken|api[_-]?key|apikey|access[_-]?token|token)=)[^&\s'\"]+"),
    re.compile(r"(?i)(Authorization:\s*(?:Bearer|Token)\s+)\S+"),
]
_installed = False


def redact(text: str) -> str:
    for rx in _PATTERNS:
        text = rx.sub(r"\1***", text)
    for name in SECRET_ENV:                      # the literal value, wherever it appears
        val = os.environ.get(name, "")
        if len(val) >= 8:
            text = text.replace(val, "***")
    return text


def install() -> None:
    global _installed
    if _installed:
        return
    base = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        rec = base(*args, **kwargs)
        try:
            msg = rec.getMessage()
        except Exception:                        # a malformed record: leave it to logging's own error handling
            return rec
        clean = redact(msg)
        if clean != msg:
            rec.msg, rec.args = clean, ()
        if rec.exc_info and rec.exc_info[1] is not None and not rec.exc_text:
            rec.exc_text = redact(logging.Formatter().formatException(rec.exc_info))
        return rec

    logging.setLogRecordFactory(factory)
    _installed = True
