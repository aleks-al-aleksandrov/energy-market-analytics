"""Which CI jobs a change needs.  python3 -m src.ci_scope   (first step of ci.yml's lint job)

On 21 Dec 2026 GitHub stopped starting jobs on this private repository ("spending limit"), and the live forecast missed a
delivery day. CI had used about 1,580 of the month's 2,500 billed minutes and the forecast about 800, because every push ran
every job: a version bump in the web app also installed the whole Python pipeline, and a merge ran it all a second time.

So a pull request runs only the jobs its files can break, and a merge to main re-runs lint and the fast tests only (its pull
request has already run the rest on the merged code). The seven tests marked slow took most of the 9 minutes a test run costs;
they run whenever the code they cover changes. When in doubt everything runs: an unknown path, a change to the workflows or to
this file, a file list git cannot give, the weekly run and a manual run. Standard library only, so it runs before any install.

Prints one `job=true|false` line per job and appends the same lines to $GITHUB_OUTPUT when that is set.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable

JOBS = ("test", "slow", "web", "ui", "pipeline", "security")     # slow: the end-to-end tests and the coverage floor, in the test job
ALL = frozenset(JOBS)

# First match wins. A trailing slash is a folder, anything else is an exact file. The weekly run still covers every job.
RULES: tuple[tuple[str, frozenset[str]], ...] = (
    (".github/workflows/ci.yml", ALL),
    ("src/ci_scope.py", ALL),
    (".github/", frozenset({"test"})),                              # the other workflows are checked by tests
    ("web/", frozenset({"web"})),
    ("reports/api/", frozenset({"test", "web", "ui"})),             # the payloads the web app is type-checked against
    ("reports/", frozenset({"test", "ui"})),
    ("app/", frozenset({"test", "slow", "ui"})),
    (".streamlit/", frozenset({"test", "ui"})),
    ("scripts/ui/", frozenset({"ui"})),
    ("src/", frozenset({"test", "slow", "ui", "pipeline"})),        # the dashboard imports src; pipeline-deps imports all of it
    ("api/", frozenset({"test"})),
    ("tests/", frozenset({"test", "slow"})),
    ("scripts/", frozenset({"test"})),
    ("docs/research/", frozenset()),                                # notes; docs/experiments is read by the study audit
    ("docs/", frozenset({"test"})),
    ("README.md", frozenset({"test"})),
    ("CHANGELOG.md", frozenset()),
    ("MODEL_CARD.md", frozenset({"test"})),
)


def jobs_for(path: str) -> frozenset[str]:
    for rule, jobs in RULES:
        if path == rule or (rule.endswith("/") and path.startswith(rule)):
            return jobs
    return ALL                                                      # requirements, pyproject, Dockerfile, anything new


def scope(event: str, files: Iterable[str] | None, merged_pr: bool = False) -> dict[str, bool]:
    """The jobs to run. `files` is None when the change could not be read; `merged_pr`: a push that is a merge commit."""
    files = list(files) if files is not None else []
    if event not in ("pull_request", "push") or not files:
        need = ALL
    else:
        need = frozenset().union(*(jobs_for(f) for f in files))
        if event == "pull_request":
            need |= {"security"}                                    # a secret can be committed in any file
        elif merged_pr:
            need &= {"test"}
        else:
            need |= {"security"}                                    # pushed straight to main: no pull request checked it
    return {j: j in need for j in JOBS}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def changed_files(event: str, before: str = "") -> tuple[list[str] | None, bool]:
    """(changed files or None, whether HEAD is a merge commit). Needs a checkout with fetch-depth 2."""
    try:
        merge = len(_git("rev-list", "--parents", "-n", "1", "HEAD").split()) == 3
        base = "HEAD^1"                                             # a pull request is checked out merged into its base
        if event == "push" and before.strip("0"):
            _git("fetch", "--quiet", "--depth=1", "origin", before)  # a push can hold several commits
            base = before
        out = _git("diff", "--name-only", "--no-renames", "-z", base, "HEAD")
        return [f for f in out.split("\0") if f], merge
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"::warning::could not list the changed files, so every job runs ({e})")
        return None, False


def main() -> None:
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    files, merge = changed_files(event, os.environ.get("BEFORE", "")) if event in ("pull_request", "push") else (None, False)
    lines = [f"{job}={'true' if run else 'false'}" for job, run in scope(event, files, merge).items()]
    print(f"{event or 'local'}: {'all files' if files is None else f'{len(files)} changed files'}{', merge commit' if merge else ''}")
    print("\n".join(lines))
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
