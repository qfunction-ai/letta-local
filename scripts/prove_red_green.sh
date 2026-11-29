#!/usr/bin/env bash
# usage: scripts/prove_red_green.sh <fix-commit> <pytest-node> [<pytest-node>...]
set -euo pipefail
fix="$1"; shift
wt="$(mktemp -d)"; trap 'git worktree remove --force "$wt" >/dev/null 2>&1 || true' EXIT
git worktree add -q --detach "$wt" "$fix"
# product files the fix changed (tests excluded) go back to the parent; tests stay at the fix
# macOS's bash 3.2 lacks mapfile — use a portable read loop
prod=()
while IFS= read -r f; do prod+=("$f"); done < <(git diff --name-only "$fix^" "$fix" -- . ':(exclude)tests/**')
[ "${#prod[@]}" -gt 0 ] || { echo "no product files in $fix"; exit 2; }
git -C "$wt" checkout -q "$fix^" -- "${prod[@]}"
echo "== RED (product at $fix^, tests at $fix) =="
if (cd "$wt" && python -m pytest -q "$@"); then echo "RED FAILED: tests pass without the fix"; exit 1; fi
git -C "$wt" checkout -q "$fix" -- "${prod[@]}"
echo "== GREEN (all at $fix) =="
(cd "$wt" && python -m pytest -q "$@")
echo "RED-GREEN OK: $fix"
