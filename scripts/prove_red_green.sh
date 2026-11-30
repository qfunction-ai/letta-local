#!/usr/bin/env bash
# usage: scripts/prove_red_green.sh <fix-commit> <pytest-node> [<pytest-node>...]
# Optional: TESTS_FROM=<rev> copies the test files named in the nodes from
# <rev> into the worktree (for tests written after the fix, e.g. R-1/R-3).
# v1.1: only pytest exit 1 (tests failed) counts as RED; any other exit
# (2 interrupted, 3 internal, 4 usage/file not found, 5 no tests) is an ERROR.
set -euo pipefail
fix="$1"; shift
wt="$(mktemp -d)"; trap 'git worktree remove --force "$wt" >/dev/null 2>&1 || true' EXIT
git worktree add -q --detach "$wt" "$fix"
if [ -n "${TESTS_FROM:-}" ]; then
  for node in "$@"; do
    f="${node%%::*}"
    mkdir -p "$wt/$(dirname "$f")"
    git show "${TESTS_FROM}:$f" > "$wt/$f"
    echo "test file $f taken from ${TESTS_FROM} ($(git rev-parse --short "${TESTS_FROM}")), sha256 $(sha256sum "$wt/$f" | cut -c1-16)"
  done
fi
# product files the fix changed (tests excluded) go back to the parent; tests stay at the fix
# macOS's bash 3.2 lacks mapfile — use a portable read loop
prod=()
while IFS= read -r f; do prod+=("$f"); done < <(git diff --name-only "$fix^" "$fix" -- . ':(exclude)tests/**')
[ "${#prod[@]}" -gt 0 ] || { echo "no product files in $fix"; exit 2; }
git -C "$wt" checkout -q "$fix^" -- "${prod[@]}"
echo "== RED (product at $fix^, tests at ${TESTS_FROM:-$fix}) =="
set +e; (cd "$wt" && python -m pytest -q "$@"); rc=$?; set -e
case "$rc" in
  0) echo "RED FAILED: tests pass without the fix"; exit 1 ;;
  1) : ;;
  *) echo "RED ERROR: pytest exit $rc (not a test failure) — fix the run, this is not a red"; exit 3 ;;
esac
git -C "$wt" checkout -q "$fix" -- "${prod[@]}"
echo "== GREEN (all at $fix) =="
(cd "$wt" && python -m pytest -q "$@")
echo "RED-GREEN OK: $fix"
