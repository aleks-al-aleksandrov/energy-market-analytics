"""API keys must never appear in log output (src/redact.py). All values below are made up."""
import logging

from src import redact


def test_redact_patterns(monkeypatch):
    monkeypatch.setenv("ENTSOE_API_KEY", "fake-key-0000-1111")
    s = "599 Server Error for url: https://x/api?documentType=A44&securityToken=FAKETOKEN123&periodStart=1"
    assert "FAKETOKEN123" not in redact.redact(s) and "securityToken=***&periodStart=1" in redact.redact(s)
    assert redact.redact("key is fake-key-0000-1111 here") == "key is *** here"
    assert redact.redact("https://a?apikey=XYZ") == "https://a?apikey=***"
    assert redact.redact("Authorization: Bearer abc.def") == "Authorization: Bearer ***"


def test_log_records_are_redacted(caplog):
    import src  # noqa: F401  (installs the record factory)
    log = logging.getLogger("ingest")
    with caplog.at_level(logging.WARNING):
        log.warning("attempt %d failed for %s: %s", 1, "BG.parquet", "url?securityToken=NOTREAL-AAAA&x=1")
        try:
            raise RuntimeError("GET https://h/api?securityToken=NOTREAL-BBBB")
        except RuntimeError:
            log.exception("failed")
    assert "NOTREAL-AAAA" not in caplog.text and "NOTREAL-BBBB" not in caplog.text
    assert "securityToken=***" in caplog.text
