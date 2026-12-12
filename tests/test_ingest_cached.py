"""ingest.cached: a finished month that ENTSO-E answers empty on every attempt is stored as "no data"; other failures are not."""
import pandas as pd

from src import ingest


def _no_sleep(monkeypatch):
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    try:
        import entsoe.exceptions  # noqa: F401
    except ImportError:          # the light CI install has no entsoe-py: give cached() the one name it imports
        import sys
        import types
        exc = types.ModuleType("entsoe.exceptions")
        exc.NoMatchingDataError = type("NoMatchingDataError", (Exception,), {})
        monkeypatch.setitem(sys.modules, "entsoe", types.ModuleType("entsoe"))
        monkeypatch.setitem(sys.modules, "entsoe.exceptions", exc)


def test_empty_reply_every_attempt_is_stored_as_no_data(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    calls = []

    def fetch():
        calls.append(1)
        raise AttributeError("'NoneType' object has no attribute 'text'")

    path = tmp_path / "afrr_2025-08.parquet"
    out = ingest.cached(path, fetch, retries=3)
    assert out is not None and out.empty and path.exists() and len(calls) == 3
    assert ingest.cached(path, fetch, retries=3).empty and len(calls) == 3      # not asked again


def test_network_failure_is_not_cached(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)

    def fetch():
        raise ConnectionError("timeout")

    path = tmp_path / "prices_2026-11.parquet"
    assert ingest.cached(path, fetch, retries=2) is None and not path.exists()


def test_empty_reply_in_current_month_is_not_cached(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)

    def fetch():
        raise AttributeError("'NoneType' object has no attribute 'text'")

    path = tmp_path / "afrr_2026-12.parquet"
    out = ingest.cached(path, fetch, retries=2, is_complete=False)
    assert out is None and not path.exists()          # the current month is retried next run


def test_success_after_a_retry(tmp_path, monkeypatch):
    _no_sleep(monkeypatch)
    tries = iter([ConnectionError("x"), pd.DataFrame({"v": [1.0]})])

    def fetch():
        r = next(tries)
        if isinstance(r, Exception):
            raise r
        return r

    path = tmp_path / "load_2026-10.parquet"
    assert ingest.cached(path, fetch, retries=3)["v"].tolist() == [1.0] and path.exists()


def test_get_does_not_retry_auth_or_payment_errors(monkeypatch):
    import pytest
    import requests

    _no_sleep(monkeypatch)
    calls = []

    def fake_get(url, **kw):
        calls.append(url)
        r = requests.Response()
        r.status_code = 402
        r.url = url
        return r

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    with pytest.raises(requests.HTTPError):
        ingest._get("https://example.invalid/x")
    assert len(calls) == 1


def test_a_month_is_complete_only_when_whole_and_over():
    tz = "Europe/Sofia"
    nov1, dec1 = pd.Timestamp("2026-11-01", tz=tz), pd.Timestamp("2026-12-01", tz=tz)
    nov28 = pd.Timestamp("2026-11-28", tz=tz)
    # run_all --ingest-only on 28 November: the chunk is 1-28 November (27 days), the month is still running
    assert not ingest.whole_month(nov1, nov28, today=nov28)
    # the forecast step on the same day asks up to 1 December: not over yet either
    assert not ingest.whole_month(nov1, dec1, today=nov28)
    assert ingest.whole_month(nov1, dec1, today=dec1)
    # February has 28 days; a chunk that starts mid-month is never final
    assert ingest.whole_month(pd.Timestamp("2026-02-01", tz=tz), pd.Timestamp("2026-03-01", tz=tz), today=dec1)
    assert not ingest.whole_month(pd.Timestamp("2026-10-03", tz=tz), nov1, today=dec1)


def test_a_stored_month_with_a_missing_tail_is_found():
    e = pd.Timestamp("2026-12-01", tz="Europe/Sofia")
    idx = pd.date_range("2026-10-31 22:00", "2026-11-27 21:00", freq="h", tz="UTC")     # stops at the end of 27 November
    assert ingest.truncated(pd.DataFrame({"v": 1.0}, index=idx), e)
    full = pd.date_range("2026-10-31 22:00", "2026-11-30 21:00", freq="h", tz="UTC")
    assert not ingest.truncated(pd.DataFrame({"v": 1.0}, index=full), e)
    assert not ingest.truncated(pd.DataFrame(), e)                                       # "no data" stays as it is


def test_ttf_falls_back_to_latest_quote_when_history_needs_payment(tmp_path, monkeypatch):
    import requests

    _no_sleep(monkeypatch)
    monkeypatch.setattr(ingest.C, "DATA_RAW", tmp_path)
    monkeypatch.setenv("OILPRICE_API_KEY", "test-key")
    monkeypatch.setattr(ingest, "load_dotenv", lambda *a, **k: None, raising=False)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: None)

    def fake_get(url, **kw):
        r = requests.Response()
        r.url = url
        if url == ingest.OILPRICE_URL:
            r.status_code = 402
            r._content = b'{"error": "Historical data requires paid access"}'
            r.raise_for_status()
        r.status_code = 200
        r._content = b'{"data": {"price": 80.88, "created_at": "2026-12-04T17:03:08Z"}}'
        return r

    from src import ingest_fuels
    monkeypatch.setattr(ingest_fuels, "_get", fake_get)        # the fuel downloads live in src/ingest_fuels.py (F4)
    ingest.ingest_ttf_daily(force=True)
    s = pd.read_parquet(tmp_path / "fuels" / "ttf_daily.parquet").iloc[:, 0]
    assert s.to_dict() == {pd.Timestamp("2026-12-04"): 80.88}
