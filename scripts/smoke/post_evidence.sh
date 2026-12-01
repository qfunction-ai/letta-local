#!/usr/bin/env bash
# scripts/smoke/post_evidence.sh  (reviewer-authored, the maintainer 15:02 PT; commit unchanged)
#
# Runs a rig and posts ITS OWN output to the review issue, so no person or
# agent transcribes results. The comment carries: git HEAD, tree state, the
# rig script's sha256, the image id/created time, the run's exit code, and
# the complete log (sha256 + line count) in a <details> block. Logs over
# GitHub's comment limit are split into numbered parts, each with its sha256.
#
# Usage:
#   EVIDENCE_ISSUE=2 EVIDENCE_LABEL=v76 SMOKE_IMAGE=... SMOKE_PROMPT_MODEL=... scripts/smoke/post_evidence.sh smoke
#   EVIDENCE_ISSUE=2 EVIDENCE_LABEL=upg1 UPG_FROM=0.16.41 OLD_IMAGE=... NEW_IMAGE=... scripts/smoke/post_evidence.sh upg
#   EVIDENCE_ISSUE=2 EVIDENCE_LABEL=k8 SMOKE_IMAGE=... scripts/smoke/post_evidence.sh keys   # runs scripts/smoke/endpoint_key_witness.sh
#   EVIDENCE_DRY_RUN=1 ...       # write the comment bodies to a temp dir (or $EVIDENCE_OUT) instead of posting
#   scripts/smoke/post_evidence.sh self-test                  # fixtures only; never posts
# The run's environment passes through (SMOKE_IMAGE, SMOKE_MODEL,
# SMOKE_PROMPT_MODEL, OLD_IMAGE, NEW_IMAGE, ...). The secret scan runs on the
# log BEFORE anything is posted; on a hit nothing is posted (exit 2).
# A failed post exits 3. P0-1/P0-13: before the rig runs, a preflight
# refuses (exit 4, nothing run, nothing posted) when the rig's inputs are
# missing, when EVIDENCE_ISSUE is unset (no default issue), or when the
# GitHub credentials can't read the issue. GitHub access comes from
# GH_TOKEN, or from GH_TOKEN_CMD (a command that prints a token), which
# runs before the preflight and again before posting, so an hourly token
# minted at the start of a long run is not stale by the time it posts.
set -uo pipefail

REPO="${EVIDENCE_REPO:-qfunction-ai/review-lettalocal}"
ISSUE="${EVIDENCE_ISSUE:-}"
cd "$(dirname "$0")/../.." || exit 1

sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

# Builds the comment bodies (and posts them unless dry-run). Args: kind rig log rc outdir
build_and_post() {
  python3 - "$@" <<'PY'
import hashlib, json, os, re, subprocess, sys
kind, rig, log, rc, outdir = sys.argv[1:6]
dry = os.environ.get("EVIDENCE_DRY_RUN") == "1"
raw = open(log, "rb").read()
text = raw.decode("utf-8", errors="replace")
# P0-4: the one secret scan (scripts/secret_scan.py) runs on the log before anything is built or posted.
# A missing or failing scanner refuses too (fail closed).
_scan = subprocess.run([sys.executable, os.path.join("scripts", "secret_scan.py"), log], capture_output=True, text=True)
if _scan.returncode != 0:
    _why = (_scan.stdout.strip() or _scan.stderr.strip() or f"exit {_scan.returncode}")[:300]
    print(f"REFUSED: secret scan ({_why}) - nothing posted", file=sys.stderr)
    sys.exit(2)
def sh(*cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e: return f"unavailable ({e.__class__.__name__})"
head = sh("git", "rev-parse", "HEAD")
dirty = sh("git", "status", "--porcelain")
rig_sha = hashlib.sha256(open(rig, "rb").read()).hexdigest()
log_sha = hashlib.sha256(raw).hexdigest()
images = [v for v in dict.fromkeys(os.environ.get(k, "") for k in ("SMOKE_IMAGE", "OLD_IMAGE", "NEW_IMAGE")) if v]
img_lines = [f"- `{i}`: `{sh('docker', 'image', 'inspect', '--format', '{{.Id}} created={{.Created}}', i) or 'not found'}`" for i in images]
envs = [f"`{k}={os.environ[k]}`" for k in ("SMOKE_IMAGE", "SMOKE_MODEL", "SMOKE_PROMPT_MODEL", "OLD_IMAGE", "NEW_IMAGE") if os.environ.get(k)]
label = os.environ.get("EVIDENCE_LABEL", "unlabelled")
fence = "~" * max(4, max((len(m) for m in re.findall(r"~{4,}", text)), default=0) + 1)
header = "\n".join([
    f"<!-- evidence:post_evidence.sh kind={kind} label={label} -->",
    f"## Evidence ({kind}, {label}), posted by `scripts/smoke/post_evidence.sh`, not transcribed",
    f"- git HEAD: `{head}`" + ("" if not dirty else f" (tree NOT clean: {len(dirty.splitlines())} entr{'y' if len(dirty.splitlines()) == 1 else 'ies'})"),
    f"- rig: `{rig}` sha256 `{rig_sha}`",
    f"- exit code: `{rc}`",
    f"- log: {len(text.splitlines())} lines, {len(raw)} bytes, sha256 `{log_sha}`",
    *(["- env: " + " ".join(envs)] if envs else []),
    *(["- images:"] + img_lines if img_lines else []),
])
LIMIT = 60000
lines = text.splitlines(keepends=True)
parts, cur = [], ""
for l in lines:
    if len(cur) + len(l) > LIMIT - len(header) - 400 and cur:
        parts.append(cur); cur = ""
    cur += l
parts.append(cur)
bodies = []
for n, p in enumerate(parts, 1):
    psha = hashlib.sha256(p.encode("utf-8")).hexdigest()
    body = header + f"\n\n<details><summary>log part {n}/{len(parts)} (sha256 {psha})</summary>\n\n{fence}text\n{p}{'' if p.endswith(chr(10)) else chr(10)}{fence}\n</details>\n"
    bodies.append(body)
os.makedirs(outdir, exist_ok=True)
for n, b in enumerate(bodies, 1):
    path = os.path.join(outdir, f"evidence-{label}-part{n}.md")
    open(path, "w", encoding="utf-8").write(b)
    if dry:
        print(f"DRY RUN: wrote {path}")
        continue
    r = subprocess.run(["gh", "api", "-X", "POST", f"repos/{os.environ.get('EVIDENCE_REPO_RESOLVED')}/issues/{os.environ.get('EVIDENCE_ISSUE_RESOLVED')}/comments",
                        "--input", "-", "--jq", ".html_url"], input=json.dumps({"body": b}), capture_output=True, text=True)
    if r.returncode != 0:
        print(f"POST FAILED for part {n}: {r.stderr.strip()[:300]}", file=sys.stderr); sys.exit(3)
    print(f"posted part {n}/{len(bodies)}: {r.stdout.strip()}")
PY
}

fresh_token() { if [ -n "${GH_TOKEN_CMD:-}" ]; then GH_TOKEN="$(sh -c "$GH_TOKEN_CMD")" || return 1; export GH_TOKEN; fi; }

preflight() {  # $1 = smoke|upg. Returns 4 with nothing run when a requirement is missing.
  local kind="$1" missing="" v
  case "$kind" in
    smoke) for v in SMOKE_IMAGE SMOKE_PROMPT_MODEL; do [ -n "${!v:-}" ] || missing="$missing $v"; done ;;
    keys)  [ -n "${SMOKE_IMAGE:-}" ] || missing="$missing SMOKE_IMAGE" ;;
    upg)   for v in UPG_FROM OLD_IMAGE NEW_IMAGE; do [ -n "${!v:-}" ] || missing="$missing $v"; done ;;
  esac
  [ "${EVIDENCE_DRY_RUN:-}" = "1" ] || [ -n "$ISSUE" ] || missing="$missing EVIDENCE_ISSUE"
  if [ -n "$missing" ]; then echo "REFUSED: set$missing (nothing was run)" >&2; return 4; fi
  [ "${EVIDENCE_DRY_RUN:-}" = "1" ] && return 0
  fresh_token || { echo "REFUSED: GH_TOKEN_CMD failed (nothing was run)" >&2; return 4; }
  gh api "repos/$REPO/issues/$ISSUE" --jq .number >/dev/null 2>&1 \
    || { echo "REFUSED: the GitHub credentials can't read $REPO#$ISSUE; set GH_TOKEN or GH_TOKEN_CMD (nothing was run)" >&2; return 4; }
}

run_kind() {  # $1 = smoke|upg|keys
  local kind="$1" rig
  case "$kind" in
    smoke) rig="scripts/smoke/smoke_test.sh" ;;
    upg)   rig="scripts/smoke/upg_witness.sh" ;;
    keys)  rig="scripts/smoke/endpoint_key_witness.sh" ;;
    *) echo "usage: $0 smoke|upg|keys|self-test" >&2; return 1 ;;
  esac
  [ -f "$rig" ] || { echo "missing $rig" >&2; return 1; }
  preflight "$kind" || return 4
  local log; log="$(mktemp)"
  bash "$rig" > "$log" 2>&1
  local rc=$?
  [ "${EVIDENCE_DRY_RUN:-}" = "1" ] || fresh_token || echo "warning: GH_TOKEN_CMD failed before posting; using the current token" >&2
  EVIDENCE_REPO_RESOLVED="$REPO" EVIDENCE_ISSUE_RESOLVED="$ISSUE" build_and_post "$kind" "$rig" "$log" "$rc" "${EVIDENCE_OUT:-$(mktemp -d)}"
  local prc=$?
  echo "rig exit code: $rc; post exit code: $prc; local log: $log"
  return $prc
}

self_test() {
  local d; d="$(mktemp -d)"; local fail=0
  export EVIDENCE_DRY_RUN=1 EVIDENCE_LABEL=selftest
  printf '== LettaLocal smoke test ==\n  PASS  1. one\n~~~~ odd fence in output\n  INVALID  2. two\n' > "$d/clean.log"
  build_and_post smoke scripts/smoke/smoke_test.sh "$d/clean.log" 3 "$d/out1" >/dev/null || { echo "  BAD   clean log not built"; fail=1; }
  # round trip: the log inside the body must be byte-identical to the input
  python3 - "$d/out1/evidence-selftest-part1.md" "$d/clean.log" <<'PY' || fail=1
import re, sys
b = open(sys.argv[1]).read(); want = open(sys.argv[2]).read()
m = re.search(r"\n(~{4,})text\n(.*?)\1\n</details>", b, re.S)
ok = m and m.group(2) == want and "exit code: `3`" in b
print("  ok    round trip + exit code" if ok else "  BAD   round trip / exit code"); sys.exit(0 if ok else 1)
PY
  printf '  PASS  1. one\n  token=ghp_%s\n' "abcdefghijklmnopqrstuvwxyz0123" > "$d/secret.log"
  if build_and_post smoke scripts/smoke/smoke_test.sh "$d/secret.log" 0 "$d/out2" >/dev/null 2>&1; then echo "  BAD   secret not refused"; fail=1
  elif [ -e "$d/out2" ]; then echo "  BAD   secret refused but files written"; fail=1; else echo "  ok    secret refused, nothing written"; fi
  python3 -c "
import sys
for i in range(3000): print(f'  PASS  {i}. ' + 'x'*40)" > "$d/big.log"
  build_and_post smoke scripts/smoke/smoke_test.sh "$d/big.log" 0 "$d/out3" >/dev/null || fail=1
  python3 - "$d/out3" "$d/big.log" <<'PY' || fail=1
import glob, re, sys
parts = sorted(glob.glob(sys.argv[1] + "/evidence-selftest-part*.md"), key=lambda p: int(re.search(r"part(\d+)", p).group(1)))
got = "".join(re.search(r"\n(~{4,})text\n(.*?)\1\n</details>", open(p).read(), re.S).group(2) for p in parts)
ok = len(parts) > 1 and all(len(open(p).read()) < 65536 for p in parts) and got == open(sys.argv[2]).read()
print(f"  ok    split into {len(parts)} parts under the limit, reassembles exactly" if ok else "  BAD   split"); sys.exit(0 if ok else 1)
PY
  rm -rf "$d"
  [ "$fail" = 0 ] && echo "== post_evidence self-test: all passed ==" || echo "== post_evidence self-test: FAILED =="
  return $fail
}

case "${1:-}" in
  self-test) self_test ;;
  smoke|upg|keys) run_kind "$1" ;;
  *) echo "usage: $0 smoke|upg|keys|self-test" >&2; exit 1 ;;
esac
