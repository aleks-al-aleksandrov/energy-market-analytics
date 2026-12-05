#!/usr/bin/env bash
# Push the current branch; if someone pushed meanwhile, rebase on top of it and try again (3 attempts). ADR-0003.
set -uo pipefail
branch="$(git rev-parse --abbrev-ref HEAD)"
for i in 1 2 3; do
  git push origin "HEAD:$branch" && exit 0
  echo "push failed (attempt $i); rebasing on origin/$branch"
  sleep $((i * 10))
  git fetch --depth=50 origin "$branch" && git rebase --autostash "origin/$branch" || { git rebase --abort 2>/dev/null; true; }
done
echo "::error::push failed after 3 attempts"
exit 1
