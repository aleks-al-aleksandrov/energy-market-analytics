"""H2: the published forecast feed matches its documented schema (reports/api/v1/schema, docs/data-feed.md)."""
import json
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")          # installed with Streamlit (altair), pinned in requirements-lock.txt
ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "reports/api/v1/schema/forecast_latest.schema.json").read_text(encoding="utf-8"))


def _check(payload):
    jsonschema.Draft202012Validator(SCHEMA, format_checker=jsonschema.FormatChecker()).validate(payload)


def test_the_schema_is_valid():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)


def test_the_committed_feed_matches():
    p = ROOT / "reports/api/v1/forecast_latest.json"
    if not p.exists():
        pytest.skip("no published feed")
    _check(json.loads(p.read_text(encoding="utf-8")))


def test_the_payload_the_service_builds_now_matches():
    from src import serving
    _check(json.loads(json.dumps(serving.forecast_latest(), default=str)))


def test_no_forecast_yet_matches_and_a_broken_feed_does_not():
    _check({"available": False, "reason": "no forecast has been published yet"})
    good = json.loads((ROOT / "reports/api/v1/forecast_latest.json").read_text(encoding="utf-8"))
    for broken in ({**good, "hours": good["hours"][:5]}, {**good, "unit": "EUR/kWh"},
                   {**good, "hours": [{**good["hours"][0], "forecast": "high"}] * 24}):
        with pytest.raises(jsonschema.ValidationError):
            _check(broken)
