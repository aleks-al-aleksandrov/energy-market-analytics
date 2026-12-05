"""Shared test setup: no test writes into the real reports/ (the daily workflow's published record)."""
import pytest


@pytest.fixture(autouse=True)
def _isolated_registry(tmp_path_factory, monkeypatch):
    """Model saves in tests record their checksums in a temporary file, never in reports/state_checksums.json."""
    from src import registry
    monkeypatch.setattr(registry, "CHECKSUMS", tmp_path_factory.mktemp("registry") / "state_checksums.json")
    monkeypatch.setattr(registry, "SAVED", [])
