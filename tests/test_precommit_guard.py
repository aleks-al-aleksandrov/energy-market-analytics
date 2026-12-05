"""Pre-commit guard (ADR-0003 #33): private paths, local .env values and token shapes are refused; values are never printed."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("guard", Path(__file__).resolve().parents[1] / "scripts" / "precommit_guard.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ROOT", tmp_path)
    return tmp_path


@pytest.mark.parametrize("path", [".env", "app/.env.local", "interview_prep/notes.md", "INTERVIEW_CONTEXT.md",
                                  ".streamlit/secrets.toml", "deploy/key.pem"])
def test_private_paths_are_refused(repo, path):
    assert G.problems([path], {})


def test_env_value_is_found_but_never_printed(repo, capsys):
    (repo / ".env").write_text("ENTSOE_API_KEY=abcd1234-not-a-real-key\nSHORT=x\n")
    (repo / "notes.md").write_text("pasted abcd1234-not-a-real-key by mistake")
    secrets = G.env_values(repo / ".env")
    assert set(secrets) == {"ENTSOE_API_KEY"}                  # short values are ignored
    found = G.problems(["notes.md"], secrets)
    assert found == ["notes.md: contains the value of ENTSOE_API_KEY from .env"]
    assert "abcd1234" not in " ".join(found)


def test_token_shapes_and_allowlist(repo):
    tok = "ghp_" + "a" * 36
    (repo / "a.py").write_text(f"TOKEN = '{tok}'\n")
    (repo / "b.py").write_text(f"EXAMPLE = '{tok}'  # pragma: allowlist secret\n")
    (repo / "c.py").write_text("x = 1\n")
    assert G.problems(["a.py"], {}) == ["a.py: looks like a GitHub token"]
    assert G.problems(["b.py", "c.py"], {}) == []


def test_main_exit_code(repo):
    (repo / "ok.py").write_text("print('hi')\n")
    assert G.main(["ok.py"]) == 0 and G.main([".env"]) == 1
