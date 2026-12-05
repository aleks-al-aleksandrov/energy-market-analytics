"""Pre-commit guard (ADR-0003 #33): refuse private files and anything that looks like a secret.

Checks the files being committed for:
  * paths that must never be committed (.env, interview notes, Streamlit secrets);
  * the literal value of any key in the local .env (compared, never printed);
  * common token shapes (GitHub, Telegram, AWS, private keys).
Standard library only. Exit code 1 blocks the commit and names the file and the rule, never the value.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = [re.compile(p) for p in (
    r"(^|/)\.env$", r"(^|/)\.env\.", r"^interview_prep/", r"(^|/)INTERVIEW_CONTEXT\.md$",
    r"(^|/)\.streamlit/secrets\.toml$", r"(^|/)\.claude/settings\.local\.json$", r"\.pem$", r"(^|/)id_(rsa|ed25519)$",
)]
PATTERNS = {
    "GitHub token": re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{60,}\b"),
    "Telegram bot token": re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
ALLOW_MARK = "pragma: allowlist secret"


def env_values(path: Path = ROOT / ".env") -> dict[str, str]:
    """Values of the local .env worth protecting (8+ characters), keyed by name."""
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")
                if len(v) >= 8:
                    out[k.strip()] = v
    return out


def problems(files: list[str], secrets: dict[str, str]) -> list[str]:
    found = []
    for name in files:
        rel = name.replace("\\", "/")
        if any(rx.search(rel) for rx in FORBIDDEN):
            found.append(f"{rel}: this file must never be committed")
            continue
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for key, value in secrets.items():
            if value in text:
                found.append(f"{rel}: contains the value of {key} from .env")
        for label, rx in PATTERNS.items():
            for line in text.splitlines():
                if rx.search(line) and ALLOW_MARK not in line:
                    found.append(f"{rel}: looks like a {label}")
                    break
    return found


def main(argv: list[str]) -> int:
    found = problems(argv, env_values())
    for f in found:
        print(f"blocked: {f}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
