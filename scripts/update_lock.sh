#!/usr/bin/env bash
# Rebuild requirements-lock.txt with a resolver, so the pinned set always installs together.
# The lock covers requirements.txt and app/requirements.txt for Python 3.12 on Linux, Windows and macOS
# (platform-only packages carry markers); torch comes from the PyTorch CPU index, as in the workflows.
#
#   scripts/update_lock.sh                    keep every current pin; only add or drop what the requirements changed
#   scripts/update_lock.sh -P holidays        upgrade one package, plus whatever it needs (repeat -P for more)
#   scripts/update_lock.sh --upgrade          newest versions that install together (review majors one by one)
#
# Then run the tests and open a pull request: CI installs the pipeline from the new lock and audits it for vulnerabilities.
set -euo pipefail
cd "$(dirname "$0")/.."
uv pip compile requirements.txt app/requirements.txt \
  --universal --python-version 3.12 \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
  --custom-compile-command "scripts/update_lock.sh" \
  --output-file requirements-lock.txt "$@"
