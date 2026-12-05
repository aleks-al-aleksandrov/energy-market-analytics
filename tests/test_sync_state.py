"""Local state sync (ADR-0003 #8): archives unpack only inside the data home; nothing is downloaded in a dry run."""
import io
import tarfile

import pytest

from src import sync_state


def _tar(path, members):
    with tarfile.open(path, "w:gz") as t:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def test_unpack_keeps_files_inside(tmp_path):
    a = tmp_path / "models.tar.gz"
    _tar(a, [("models/final_models.joblib", b"x")])
    dest = tmp_path / "home"
    dest.mkdir()
    assert sync_state.unpack(a, dest) == ["models/final_models.joblib"]
    assert (dest / "models" / "final_models.joblib").read_bytes() == b"x"


def test_unpack_refuses_paths_that_escape(tmp_path):
    a = tmp_path / "evil.tar.gz"
    _tar(a, [("../outside.txt", b"x")])
    with pytest.raises(ValueError):
        sync_state.unpack(a, tmp_path / "home")
    assert not (tmp_path / "outside.txt").exists()


def test_dry_run_downloads_nothing(capsys, monkeypatch):
    monkeypatch.setattr(sync_state, "_gh", lambda *a: pytest.fail("no download in a dry run"))
    assert sync_state.main(["--dry-run", "--parts", "models"]) == 0
    assert "models.tar.gz" in capsys.readouterr().out
