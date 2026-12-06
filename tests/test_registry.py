"""Model registry (ADR-0003 #5, #22): checksums before any pickle is loaded, compatibility, declared upgrades."""
import json

import pandas as pd
import pytest

from src import registry


class FakeClf:
    def __init__(self, class_weight=None):
        self.class_weight = class_weight


@pytest.fixture
def reg(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "CHECKSUMS", tmp_path / "state_checksums.json")
    monkeypatch.setattr(registry, "SAVED", [])
    return tmp_path


def _bundle(schema=None, spike=None):
    b = {"models": {"point": 1, "q10": 2, "q90": 3, "spike": spike or FakeClf()}, "features": ["a", "b"],
         "trained_until": "2026-11-29", "spike_threshold_eur": 200.0}
    if schema:
        b["meta"] = {"schema": schema}
    return b


def test_save_then_load_records_the_hash(reg):
    p = reg / "m.joblib"
    digest = registry.save({"x": 1}, p, note="test")
    assert registry.load(p) == {"x": 1}
    entry = json.loads(registry.CHECKSUMS.read_text())["files"][registry.key(p)][0]
    assert entry["sha256"] == digest and entry["note"] == "test" and registry.SAVED == [registry.key(p)]


def test_a_changed_file_is_refused(reg):
    p = reg / "m.joblib"
    registry.save({"x": 1}, p)
    p.write_bytes(p.read_bytes() + b"tampered")
    with pytest.raises(registry.IntegrityError):
        registry.load(p)


def test_first_use_is_trusted_once_then_enforced(reg):
    import joblib
    p = reg / "old.joblib"
    joblib.dump({"x": 1}, p)                                   # written before the registry existed
    with pytest.raises(registry.IntegrityError):
        registry.load(p, first_use_ok=False)                  # --verify trusts nothing
    assert registry.load(p) == {"x": 1}                       # the daily run trusts it once ...
    assert registry.recorded()[registry.key(p)][0]["first_use"] is True
    joblib.dump({"x": 2}, p)
    with pytest.raises(registry.IntegrityError):              # ... and from then on refuses anything unrecorded
        registry.load(p)


def test_older_recorded_versions_stay_valid(reg):
    p = reg / "m.joblib"
    registry.save({"v": 1}, p)
    v1 = p.read_bytes()
    registry.save({"v": 2}, p)
    p.write_bytes(v1)                                          # e.g. the Actions cache holds last week's snapshot
    assert registry.load(p) == {"v": 1}


def test_history_is_capped(reg, monkeypatch):
    monkeypatch.setattr(registry, "KEEP", 3)
    p = reg / "m.joblib"
    for i in range(5):
        registry.save({"v": i}, p)
    assert len(registry.recorded()[registry.key(p)]) == 3


def test_compatibility(reg):
    assert registry.check(_bundle(schema=registry.SCHEMA)) == []
    assert any("upgrade pending" in w for w in registry.check(_bundle(schema=2)))
    assert any("upgrade pending" in w for w in registry.check(_bundle()))
    with pytest.raises(registry.IncompatibleModel, match="newer"):
        registry.check(_bundle(schema=registry.SCHEMA + 1))
    broken = _bundle(schema=2)
    del broken["models"]["q90"]
    with pytest.raises(registry.IncompatibleModel, match="q90"):
        registry.check(broken)
    with pytest.raises(registry.IncompatibleModel):
        registry.check_features(_bundle(schema=2), ["a"])
    registry.check_features(_bundle(schema=2), ["a", "b", "c"])


def test_library_drift_is_a_warning(reg):
    b = _bundle(schema=2)
    b["meta"]["libraries"] = {"pandas": "0.1.0"}
    assert any(w.startswith("pandas 0.1.0") for w in registry.check(b))


def test_save_bundle_keeps_the_schema_unless_told(reg):
    p = reg / "b.joblib"
    registry.save_bundle(_bundle(), p)
    assert registry.load_bundle(p)["meta"]["schema"] == 1       # stamping 2 would skip the spike upgrade
    registry.save_bundle(_bundle(), p, schema_version=registry.SCHEMA)
    meta = registry.load_bundle(p)["meta"]
    assert meta["schema"] == registry.SCHEMA and meta["n_features"] == 2 and meta["libraries"]["pandas"]


def test_every_schema_has_a_declared_upgrade():
    assert set(registry.UPGRADES) == set(range(1, registry.SCHEMA))


def test_upgrade_refits_a_weighted_spike_model_on_a_copy(reg, monkeypatch):
    import src.ml_plus as ml_plus
    calls = []

    def fake_fit(f, feats):
        calls.append(len(f))
        return FakeClf(), 55.0
    monkeypatch.setattr(ml_plus, "fit_spike_model", fake_fit)
    old = _bundle(spike=FakeClf("balanced"))
    f = pd.DataFrame({"delivery_day": pd.to_datetime(["2026-11-28", "2026-11-29", "2026-11-30"])})
    p = reg / "b.joblib"
    new = registry.upgrade(old, f, p)
    assert calls == [2]                                         # only the bundle's own training rows
    assert new["models"]["spike"].class_weight is None and new["spike_excess_threshold_eur"] == 55.0
    assert registry.schema(new) == registry.SCHEMA and new["meta"]["upgrades"][0].startswith("1->2")
    assert old["models"]["spike"].class_weight == "balanced" and "meta" not in old      # the original is untouched
    assert registry.load_bundle(p)["meta"]["schema"] == registry.SCHEMA


def test_a_failed_upgrade_leaves_the_bundle_alone(reg, monkeypatch):
    import src.ml_plus as ml_plus

    def broken(f, feats):
        raise ValueError("no rows")
    monkeypatch.setattr(ml_plus, "fit_spike_model", broken)
    old = _bundle(spike=FakeClf("balanced"))
    with pytest.raises(ValueError):
        registry.upgrade(old, pd.DataFrame({"delivery_day": pd.to_datetime(["2026-11-28"])}), reg / "b.joblib")
    assert old["models"]["spike"].class_weight == "balanced" and not (reg / "b.joblib").exists()


def test_cli_verify_reports_unrecorded_files(reg, monkeypatch, capsys):
    import joblib

    from src import config as C
    monkeypatch.setattr(C, "MODELS_DIR", reg)
    registry.save({"ok": 1}, reg / "good.joblib")
    joblib.dump({"x": 1}, reg / "stray.joblib")
    assert registry.main([]) == 1
    out = capsys.readouterr().out
    assert "ok       " in out and "REFUSED" in out
    assert registry.main(["--trust", str(reg / "stray.joblib")]) == 0
    assert registry.main([]) == 0
