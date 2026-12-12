"""Shared test setup: no test writes into the real reports/ (the daily workflow's published record)."""
import platform
import sys
from pathlib import Path

import pytest


def pytest_report_header(config):
    """Say so when this Python is not the one CI, the daily run and Docker use (.python-version, tests/test_toolchain.py)."""
    want = (Path(__file__).resolve().parents[1] / ".python-version").read_text(encoding="utf-8").strip()
    if f"{sys.version_info.major}.{sys.version_info.minor}" != want:
        return f"Python {platform.python_version()} here, but CI, the daily run and Docker use {want} (.python-version)"
    return None


@pytest.fixture(autouse=True)
def _isolated_registry(tmp_path_factory, monkeypatch):
    """Model saves in tests record their checksums in a temporary file, never in reports/state_checksums.json."""
    from src import registry
    monkeypatch.setattr(registry, "CHECKSUMS", tmp_path_factory.mktemp("registry") / "state_checksums.json")
    monkeypatch.setattr(registry, "SAVED", [])
