"""CI runs only what a change can break (src/ci_scope.py), so it cannot use up the Actions minutes the live forecast needs."""
import re
import subprocess
from pathlib import Path

import pytest

from src import ci_scope as S

ROOT = Path(__file__).resolve().parents[1]
CI = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")


def on(event, files, **kw):
    return {j for j, run in S.scope(event, files, **kw).items() if run}


@pytest.mark.parametrize(("files", "jobs"), [
    (["web/package-lock.json"], {"web", "security"}),
    (["app/theme.py"], {"test", "slow", "ui", "security"}),
    (["src/features.py"], {"test", "slow", "ui", "pipeline", "security"}),
    (["docs/research/note.md"], {"security"}),
    (["docs/experiments/study.md"], {"test", "security"}),
    ([".github/workflows/next_day_forecast.yml"], {"test", "security"}),
    (["web/app/page.tsx", "app/theme.py"], {"web", "test", "slow", "ui", "security"}),
])
def test_a_pull_request_runs_the_jobs_its_files_can_break(files, jobs):
    assert on("pull_request", files) == jobs


@pytest.mark.parametrize("path", ["requirements-lock.txt", "pyproject.toml", "Dockerfile", "something/new.xyz",
                                  ".github/workflows/ci.yml", "src/ci_scope.py", "webhook.py"])
def test_everything_runs_for_dependencies_ci_itself_and_unknown_paths(path):
    assert on("pull_request", [path, "docs/research/note.md"]) == set(S.JOBS)


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch", ""])
def test_the_weekly_and_manual_runs_are_complete(event):
    assert on(event, ["web/README.md"]) == set(S.JOBS)


@pytest.mark.parametrize("files", [None, []])
def test_everything_runs_when_the_change_cannot_be_read(files):
    assert on("pull_request", files) == on("push", files, merged_pr=True) == set(S.JOBS)


def test_a_merge_reruns_tests_only_but_a_direct_push_is_checked_like_a_pull_request():
    assert on("push", ["src/features.py"], merged_pr=True) == {"test"}
    assert on("push", ["web/package.json"], merged_pr=True) == set()
    assert on("push", ["src/features.py"]) == on("pull_request", ["src/features.py"])


def test_every_rule_names_a_path_that_exists():
    for rule, jobs in S.RULES:
        assert (ROOT / rule).exists(), f"{rule} is gone: remove its rule"
        assert jobs <= S.ALL


def test_changed_files_reads_merges_and_pushes_of_several_commits(tmp_path, monkeypatch):
    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *a],
                              cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()

    def commit(name):
        (tmp_path / name).write_text(name, encoding="utf-8")
        git("add", name)
        git("commit", "-qm", name)
        return git("rev-parse", "HEAD")

    git("init", "-q", "-b", "main")
    first = commit("a.txt")
    commit("b.txt")
    commit("в.txt")                                             # a name git would quote without -z
    monkeypatch.chdir(tmp_path)
    git("remote", "add", "origin", str(tmp_path))
    assert S.changed_files("push", first) == (["b.txt", "в.txt"], False)
    git("checkout", "-qb", "feature", first)
    commit("c.txt")
    git("checkout", "-q", "main")
    git("merge", "-q", "--no-ff", "-m", "merge", "feature")
    assert S.changed_files("pull_request") == (["c.txt"], True)
    assert S.changed_files("push", "f" * 40)[0] is None         # an unknown commit: the caller runs everything


def test_a_change_to_code_always_runs_the_slow_tests_before_it_is_merged():
    for path in ("src/config.py", "app/theme.py", "tests/conftest.py", "requirements-lock.txt", "pyproject.toml"):
        assert {"test", "slow"} <= on("pull_request", [path]) and {"test", "slow"} <= on("push", [path])


def test_the_workflow_uses_every_answer_and_keeps_lint_first():
    for job in S.JOBS:
        assert f"{job}: ${{{{ steps.scope.outputs.{job} }}}}" in CI
        assert CI.count(f"needs.lint.outputs.{job} == 'true'") == 1
    assert CI.index("python3 -m src.ci_scope") < CI.index("Install the dev tools")
    assert re.search(r"group: ci-\$\{\{ github\.event\.pull_request\.number \|\| github\.run_id \}\}", CI)
