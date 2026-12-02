#!/usr/bin/env bash
# usage: scripts/prove_red_green.sh <fix-commit> <pytest-node> [<pytest-node>...]
# Optional: TESTS_FROM=<rev> copies the test files named in the nodes from
# <rev> into the worktree (for tests written after the fix, e.g. R-1/R-3).
# v1.1: only pytest exit 1 (tests failed) counts as RED; any other exit
# (2 interrupted, 3 internal, 4 usage/file not found, 5 no tests) is an ERROR.
# v1.2: a fix that ADDS a product file has that file removed for RED, and a fix
# that DELETES one has it restored for RED and removed for GREEN.
# v1.4: those removals go through `git rm`, so the worktree's index matches its files. `rm -f` left a
# restored file staged, and a test that reads the index (git ls-files) still saw it at GREEN.
set -euo pipefail
# v1.2: no bytecode caches. RED and GREEN rewrite product files within the same second, and a
# stale __pycache__ entry with a matching mtime and size would be loaded in place of the new source.
export PYTHONDONTWRITEBYTECODE=1
# v1.3: resolve <fix-commit> to a sha here. The worktree commands below run with -C "$wt", where a
# relative rev such as HEAD~1 would resolve against the worktree's HEAD (the fix), not the caller's.
fix="$(git rev-parse --verify --quiet "$1^{commit}")" || { echo "not a commit: $1"; exit 2; }; shift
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
prod=(); added=(); deleted=()
while IFS=$'\t' read -r st f; do
  case "$st" in
    A) added+=("$f") ;;
    D) deleted+=("$f") ;;
    *) prod+=("$f") ;;
  esac
done < <(git diff --no-renames --name-status "$fix^" "$fix" -- . ':(exclude)tests/**')
[ $(( ${#prod[@]} + ${#added[@]} + ${#deleted[@]} )) -gt 0 ] || { echo "no product files in $fix"; exit 2; }
if [ "${#prod[@]}" -gt 0 ]; then git -C "$wt" checkout -q "$fix^" -- "${prod[@]}"; fi
if [ "${#deleted[@]}" -gt 0 ]; then git -C "$wt" checkout -q "$fix^" -- "${deleted[@]}"; fi
for f in ${added[@]+"${added[@]}"}; do git -C "$wt" rm -q -f -- "$f"; echo "new in $fix, removed for RED: $f"; done
echo "== RED (product at $fix^, tests at ${TESTS_FROM:-$fix}) =="
set +e; (cd "$wt" && python -m pytest -q "$@"); rc=$?; set -e
case "$rc" in
  0) echo "RED FAILED: tests pass without the fix"; exit 1 ;;
  1) : ;;
  *) echo "RED ERROR: pytest exit $rc (not a test failure) — fix the run, this is not a red"; exit 3 ;;
esac
if [ "${#prod[@]}" -gt 0 ]; then git -C "$wt" checkout -q "$fix" -- "${prod[@]}"; fi
if [ "${#added[@]}" -gt 0 ]; then git -C "$wt" checkout -q "$fix" -- "${added[@]}"; fi
for f in ${deleted[@]+"${deleted[@]}"}; do git -C "$wt" rm -q -f -- "$f"; done
echo "== GREEN (all at $fix) =="
(cd "$wt" && python -m pytest -q "$@")
echo "RED-GREEN OK: $fix"
