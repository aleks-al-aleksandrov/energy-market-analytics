"""A dated exception silences one published vulnerability, and only until its last day (scripts/audit_deps.py)."""
import importlib.util
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CI = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
spec = importlib.util.spec_from_file_location("audit_deps", ROOT / "scripts/audit_deps.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def test_an_exception_ends_by_itself(monkeypatch):
    last = date(2027, 1, 15)
    monkeypatch.setattr(A, "EXCEPTIONS", {"CVE-1": (last, "why")})
    assert A.command(["-r", "x.txt"], last) == ["pip-audit", "-r", "x.txt", "--ignore-vuln", "CVE-1"]
    assert A.command(["-r", "x.txt"], last + timedelta(days=1)) == ["pip-audit", "-r", "x.txt"]


def test_every_exception_names_one_alert_and_says_why():
    for vuln, (last_day, why) in A.EXCEPTIONS.items():
        assert vuln.startswith(("CVE-", "GHSA-", "PYSEC-")) and isinstance(last_day, date) and len(why) > 40


def test_ci_audits_through_the_script_and_scans_for_secrets_first():
    job = CI[CI.index("\n  security:"):]
    assert job.count("python scripts/audit_deps.py") == 2 and "run: pip-audit -r app" not in job
    assert job.index("gitleaks/gitleaks-action") < job.index("pip install pip-audit")     # an alert must not skip the key scan


def test_ci_audits_what_the_web_app_ships():
    job = CI[CI.index("\n  web:"):CI.index("\n  ui:")]
    assert "npm audit --omit=dev --audit-level=high\n" in job          # blocking: no `||` after it
    assert job.index("npm ci") < job.index("npm audit") < job.index("npx next build")
