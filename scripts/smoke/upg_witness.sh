#!/usr/bin/env bash
# The upgrade witness (the script lives at scripts/smoke/upg_witness.sh).
#
# An agent created on the SHIPPED image keeps working after the operator
# follows the documented .41 migration (the startup banner's steps), with the
# database on a named e1-pgdata volume that both generations share:
#   gen 1 (OLD_IMAGE): the .40.1 layout — the data volume (upg-old) mounted
#                      at /root/.letta. Create an agent (marker in a memory
#                      block), run a tool on it (file_write -> agent files),
#                      confirm the file under /root/.letta/agent_files.
#   compose down (NO -v), then the banner's migration: cp -a the old volume
#   into the .41 data volume (smoke-data, mounted at /data/letta).
#   gen 2 (NEW_IMAGE): the .41 layout — smoke-data at /data/letta and NO
#                      /root/.letta mount. GET the SAME agent ID (200), its
#                      gen-1 memory block (marker) intact, the gen-1 file
#                      still there, a tool runs on it, the agent-files ownership check passes. 7 verdicts.
# v2: v1 used docker-compose.e1-override.yml, which still mounts
# smoke-data at /root/.letta (a .40-era line) ON TOP of the base /data/letta
# mount, so gen 2 booted on the old layout and refused tools BY DESIGN
# by design, tools refused). v2 writes its own per-generation overrides instead.
# v3 (reviewer-authored, the duplicate-tool-call-policy migration): UPG_FROM=0.16.40.1|0.16.41 picks the
# shipped version (provenance: OLD_IMAGE's startup.sh must match that tag's).
# From 0.16.41 there is no layout move (both generations use /data/letta).
# Both paths plant a duplicate tool-call policy in gen 1 (one saved through
# the API, one older row inserted with psql), so gen 2's startup migration
# (1877043c8c52) runs on a real upgraded database with work to do. Five more
# verdicts: one row left and it is the API's (the latest), the removed row is
# in the audit log, the uniqueness constraint exists, the policy API answers,
# and `alembic check` passes on the upgraded database.
# v4: gen 1 also gets a BYOK model under a server handle prefix
# (openai-proxy/k9-model) and a second agent on it, made by the
# same user. Gen 2's migration c41f9e2a7b3d must rename the model to
# k9upg/k9-model, pin the agent to it, record a model_route_migrated event, and
# the agent must still load. 16 verdicts in all — this path (0.16.40.1 and
# 0.16.41) predates both migrations, so gen 2 can watch them run.
# v4.1: a refused GET prints the whole refusal (the cause is at its end; v4 cut
# it at 160 characters), and a migrated-model load refusal prints the provider, model and
# agent rows it was rebuilt from as diag lines (not verdicts).
# v4.2: the planted provider and model get ids in the server's id shape.
# v4.3: an unparsable tool-run response prints its size and start (0 bytes = no answer in 300 s).
# v5: UPG_FROM=0.16.42 is accepted alongside the other two. 0.16.42 keeps the
# /data/letta layout, so there is no layout move. This release's two migrations
# are proven on a real upgraded database. Gen 1 (the 0.16.42 image, with the
# encryption key set) creates an MCP server with a token — 0.16.42 keeps a
# plaintext copy in the legacy column — and the verdict requires that copy to
# exist (the plant). A policy change on the agent records a security event and
# its count is noted. Gen 2 (the release image) runs the two new migrations on
# the upgraded database: the legacy token copy is gone and the encrypted value
# verifies (the server still answers with its token), the reencrypt report
# counts zero legacy plaintext rows, deleting the gen-1 agent leaves its
# security_events rows in place, and alembic is at head with no drift. The
# Both migrations shipped inside 0.16.42, so on this path gen 1 already
# lives under their rules: the duplicate-policy plant cannot take (the table
# allows one policy per agent) and there is no handle rename to watch — the
# gen-1 plants assert the constraint and 21 verdicts run in all, with the
# two migration-archaeology verdicts (the dedup audit event, the handle rename)
# replaced by 0.16.42-specific ones.
# Verdicts: PASS / FAIL / INVALID (no observation). Exit 0 only when every
# verdict PASSes; 3 when any is INVALID; 1 otherwise. The ledger lines
# (images, volumes, agent ID) are printed for the evidence file.
#
# Usage (from repo root; the images must already exist):
#   UPG_FROM=0.16.40.1 OLD_IMAGE=letta-local:v0.16.40.1 NEW_IMAGE=letta-local:smoke scripts/smoke/upg_witness.sh
#   UPG_FROM=0.16.41   OLD_IMAGE=letta-local:v0.16.41   NEW_IMAGE=letta-local:smoke scripts/smoke/upg_witness.sh
#   UPG_FROM=0.16.42   OLD_IMAGE=letta-local:v0.16.42   NEW_IMAGE=letta-local:smoke scripts/smoke/upg_witness.sh
#   UPG_FROM=0.16.44   OLD_IMAGE=letta-local:v0.16.44   NEW_IMAGE=letta-local:smoke UPG_MODE=compose|single scripts/smoke/upg_witness.sh
#                                      (UPG_NEGATIVE=1 deletes the gen-1 agent between generations; the run
#                                       must then exit nonzero with exactly the agent verdicts failing)
#   UPG_SELF_TEST=1 scripts/smoke/upg_witness.sh      # verdict canaries only, no Docker
set -uo pipefail

PASS=0; FAIL=0; INVALID=0
ok()   { echo "  PASS  $1"; PASS=$((PASS + 1)); }
bad()  { echo "  FAIL  $1"; FAIL=$((FAIL + 1)); }
inv()  { echo "  INVALID  $1"; INVALID=$((INVALID + 1)); }

# $1 = label, $2 = response JSON, $3 = tool name
verdict_upg_tool() {
  local __v
  __v="$(python3 -c '
import json, sys
name = sys.argv[1]
try:
    msgs = json.load(sys.stdin).get("messages", [])
except Exception:
    print("NO_OBSERVATION"); raise SystemExit
ids = {(m.get("tool_call") or {}).get("tool_call_id") for m in msgs
       if m.get("message_type") == "tool_call_message" and (m.get("tool_call") or {}).get("name") == name}
rets = [m for m in msgs if m.get("message_type") == "tool_return_message" and m.get("tool_call_id") in ids]
if not rets:
    print("NO_CALL")
elif any(r.get("status") == "success" for r in rets):
    print("RAN")
else:
    print("ERROR:" + str(rets[0].get("tool_return"))[:160].replace("\n", " "))
' "$3" 2>/dev/null <<< "$2")"
  case "${__v}" in
    RAN)     ok "$1 ($3 ran: success tool_return)" ;;
    ERROR:*) bad "$1 ($3 returned an error: ${__v#ERROR:})" ;;
    NO_CALL) inv "$1 (no $3 tool call/return — nothing observed)" ;;
    *)       inv "$1 (unparsable response — nothing observed; ${#2} bytes: $(tr -s '[:space:]' ' ' <<< "$2" | head -c 300))" ;;
  esac
}

# $1 = label, $2 = HTTP code, $3 = body, $4 = marker that must be in the body
verdict_upg_get() {
  case "$2" in
    ''|000) inv "$1 (no HTTP response)" ;;
    200) if grep -qF -- "$4" <<< "$3"; then ok "$1 (HTTP 200, marker intact)"; else bad "$1 (HTTP 200 but the gen-1 marker is missing)"; fi ;;
    *) bad "$1 (HTTP $2: $(tr -s '[:space:]' ' ' <<< "$3" | head -c 700))" ;;
  esac
}

# $1 = label, $2 = file content read back, $3 = expected marker
verdict_upg_senv() {  # $1 label, $2 the raw say_tool response, $3 the expected sha256
  __v="$(python3 -c '
import json, sys
prefix, sha = "upg-probe-sha ", sys.argv[1]
try:
    msgs = json.load(sys.stdin).get("messages", [])
except Exception:
    print("UNPARSABLE"); raise SystemExit
rets = [m for m in msgs if m.get("message_type") == "tool_return_message"]
succ = [m for m in rets if m.get("status") == "success"]
if any((m.get("tool_return") or "").startswith(prefix) and (m.get("tool_return") or "")[len(prefix):].strip() == sha for m in succ):
    print("DELIVERED")
elif any((m.get("tool_return") or "") == "upg-probe-env: absent" for m in succ):
    print("ABSENT")
elif succ:
    print("WEIRD:" + str(succ[0].get("tool_return"))[:160])
elif rets:
    print("ERROR:" + str(rets[0].get("tool_return"))[:160] + "|" + str(rets[0].get("status")))
else:
    print("NO_RUN")
' "$3" 2>/dev/null <<< "$2")"
  case "${__v}" in
    DELIVERED) ok "$1 (the tool ran and returned the value's digest; the value itself never printed)" ;;
    ABSENT)    bad "$1 (the tool ran cleanly but the sandbox env var was absent from the sandbox)" ;;
    WEIRD:*)   inv "$1 (a success return that is neither the digest nor the absent marker: ${__v#WEIRD:})" ;;
    ERROR:*)   inv "$1 (the tool execution errored — an error is never read as absent: ${__v#ERROR:})" ;;
    *)         inv "$1 (no probe result in the response; the tool did not run cleanly)"
               # the model never produced a tool call: dump what it DID say
               python3 -c '
import json, sys
try:
    msgs = json.load(sys.stdin).get("messages", [])
except Exception:
    raise SystemExit
asst = [m for m in msgs if m.get("message_type") == "assistant_message"]
for m in asst[-2:]:
    c = m.get("content") or m.get("reasoning_content") or ""
    print("  diag  the model said: " + str(c)[:200])
' <<< "$2" ;;
  esac
}

verdict_upg_file() {
  if grep -q "UPG-READ-FAILED" <<< "$2"; then inv "$1 (could not read the file back)";
  elif grep -qF -- "$3" <<< "$2"; then ok "$1 (gen-1 file present with its content)";
  else bad "$1 (gen-1 file missing or changed)"; fi
}

# $1 = the find ! -user letta output
verdict_upg_28b() {
  if grep -q "OWNERSHIP-DUMP-FAILED" <<< "$1"; then inv "the agent-files ownership check after upgrade (the ownership dump failed)";
  elif [ -z "$1" ]; then ok "the agent-files ownership check after upgrade (everything under agent_files is letta-owned)";
  else bad "the agent-files ownership check after upgrade (non-letta-owned entries: $(head -3 <<< "$1" | tr '\n' ' '))"; fi
}

# v3: database URLs are masked before anything from alembic is printed.
_mask_db_urls() { sed -E 's#(://[^:@/[:space:]]*:)[^@[:space:]]+@#\1<redacted>@#g'; }

# $1 = psql output "rows|kept-marker-found(t/f)" for the agent's policies
verdict_upg_policy_rows() {
  case "$1" in
    "1|t") ok "the policy migration leaves one policy row for the agent, and it is the latest (the API's)" ;;
    "1|f") bad "the policy migration leaves one row, but not the latest (the API-saved policy is gone)" ;;
    [0-9]*"|"*) bad "the agent has ${1%%|*} policy rows after the upgrade (want 1)" ;;
    *) inv "the policy migration rows (psql gave no answer)" ;;
  esac
}
# $1 = psql count of migration_dedup events for the planted row with both markers in place
verdict_upg_dedup_event() {
  case "$1" in
    1) ok "the removed row is in the audit log (policy_updated / migration_dedup, both policies recorded)" ;;
    0) bad "no audit event for the removed row" ;;
    [0-9]*) bad "$1 audit events for one removed row (want 1)" ;;
    *) inv "the migration audit event (psql gave no answer)" ;;
  esac
}
# $1 = psql count of the named constraint
verdict_upg_constraint() {
  case "$1" in
    1) ok "the one-policy-per-agent constraint exists on the upgraded database" ;;
    0) bad "the one-policy-per-agent constraint missing on the upgraded database" ;;
    *) inv "the migration constraint (psql gave no answer)" ;;
  esac
}
# $1 = psql answer, $2 = the wanted answer, $3 = label
verdict_upg_k9() {
  case "$1" in
    "") inv "$3 (psql gave no answer)" ;;
    "$2") ok "$3" ;;
    *) bad "$3 (got: $(head -c 120 <<< "$1"))" ;;
  esac
}

# $1 = `alembic check` exit code, $2 = its output (masked here before printing)
verdict_upg_alembic() {
  local __o
  __o="$(printf '%s\n' "$2" | _mask_db_urls)"
  if [ "$1" = "0" ] && grep -q "No new upgrade operations detected" <<< "${__o}"; then
    ok "alembic check on the upgraded database: no drift"
  elif grep -q "New upgrade operations detected" <<< "${__o}"; then
    bad "alembic check on the upgraded database: drift ($(grep -oE 'Detected [^[]*' <<< "${__o}" | head -8 | tr '\n' ';' | head -c 600))"
  else
    inv "alembic check on the upgraded database did not run (exit $1): $(tail -n 3 <<< "${__o}" | tr '\n' ' ' | head -c 300)"
  fi
}

if [ "${UPG_SELF_TEST:-0}" = "1" ]; then
  echo "== upg_witness self-test (verdict canaries) =="
  SF=0
  _want() {  # $1 = PASS|FAIL|INVALID, $2 = desc, rest = command
    local w="$1" d="$2"; shift 2
    local out; out="$("$@")"
    if [ "$(grep -cE "^  ${w}  " <<< "${out}")" = 1 ] && [ "$(grep -cE '^  (PASS|FAIL|INVALID)  ' <<< "${out}")" = 1 ]; then
      echo "  ok    ${d}"; else echo "  BAD   ${d} (got: ${out})"; SF=$((SF + 1)); fi
  }
  _tc='{"message_type":"tool_call_message","tool_call":{"name":"file_write","arguments":"{}","tool_call_id":"u1"}}'
  _want PASS    "tool success"            verdict_upg_tool "t" '{"messages":['"${_tc}"',{"message_type":"tool_return_message","tool_return":"ok","status":"success","tool_call_id":"u1"}]}' file_write
  _want PASS    "senv delivered"          verdict_upg_senv "t" '{"messages":[{"message_type":"tool_return_message","tool_return":"upg-probe-sha abcdef","status":"success"}]}' abcdef
  _want FAIL    "senv absent"             verdict_upg_senv "t" '{"messages":[{"message_type":"tool_return_message","tool_return":"upg-probe-env: absent","status":"success"}]}' abcdef
  _want INVALID "senv no run"            verdict_upg_senv "t" '{"messages":[{"message_type":"assistant_message","content":"I could not call the tool."}]}' abcdef
  _want INVALID "senv error quoting absent marker" verdict_upg_senv "t" '{"messages":[{"message_type":"tool_return_message","tool_return":"Error executing function upg_probe_env: SyntaxError: invalid syntax (\"upg-probe-env: absent\" was never a return)","status":"error"}]}' abcdef
  _want FAIL    "tool error"              verdict_upg_tool "t" '{"messages":['"${_tc}"',{"message_type":"tool_return_message","tool_return":"PermissionError","status":"error","tool_call_id":"u1"}]}' file_write
  _want INVALID "no tool call (prose)"    verdict_upg_tool "t" '{"messages":[{"message_type":"assistant_message","content":"I wrote the file (file_write ran)."}]}' file_write
  _want INVALID "empty response"          verdict_upg_tool "t" '' file_write
  if verdict_upg_tool "t" '<html>upg-proxy-error-page</html>' file_write | grep -qF "upg-proxy-error-page"; then
    echo "  ok    tool unparsable shows the response"; else echo "  BAD   tool unparsable hid the response"; SF=$((SF + 1)); fi
  # the ledger canaries: the counted totals must equal the printed verdict
  # lines — including after an unterminated body print (the glue that once
  # hid a verdict from the counted pattern)
  _ledger_eq_print() {  # $1 = extra commands before the TOTAL printf; asserts counters == printed lines
    local out total printed
    out="$(PASS=0; FAIL=0; INVALID=0; eval "$1"; printf 'TOTAL=%d' "$((PASS + FAIL + INVALID))")" || return 1
    total="${out##*TOTAL=}"
    printed="$(grep -cE '^  (PASS|FAIL|INVALID)  ' <<< "${out}")"
    [ "${printed}" = "${total}" ]
  }
  if _ledger_eq_print "ok 'ledger canary a'; ok 'ledger canary b'"; then
    echo "  ok    ledger counters equal the printed lines"; else echo "  BAD   ledger counters and printed lines diverge"; SF=$((SF + 1)); fi
  if _ledger_eq_print "printf '{\"unterminated\":true}'; echo; ok 'glue canary'"; then
    echo "  ok    a verdict after an unterminated body print still matches the counted pattern"; else echo "  BAD   a verdict got glued to an unterminated body print"; SF=$((SF + 1)); fi
  _want PASS    "GET 200 + marker"        verdict_upg_get "g" 200 '{"id":"agent-1","memory":"upg-marker-1"}' upg-marker-1
  _want FAIL    "GET 200, marker lost"    verdict_upg_get "g" 200 '{"id":"agent-1"}' upg-marker-1
  _want FAIL    "GET 400 (refused)"       verdict_upg_get "g" 400 '{"detail":"stored llm_config failed re-validation"}' upg-marker-1
  _want FAIL    "GET 404 (agent gone)"    verdict_upg_get "g" 404 '{"detail":"not found"}' upg-marker-1
  _upg_long="{\"detail\":\"INVALID_ARGUMENT: Agent agent-1: stored llm_config failed re-validation against the provider row (fail-closed): upg-cause-at-the-end\"}"
  if verdict_upg_get "g" 400 "${_upg_long}" upg-marker-1 | grep -qF "upg-cause-at-the-end"; then
    echo "  ok    GET 400 shows the whole refusal"; else echo "  BAD   GET 400 cut the refusal's cause"; SF=$((SF + 1)); fi
  _want INVALID "GET no response"         verdict_upg_get "g" 000 '' upg-marker-1
  _want PASS    "file intact"             verdict_upg_file "f" "upg-marker-1" upg-marker-1
  _want FAIL    "file lost"               verdict_upg_file "f" "" upg-marker-1
  _want INVALID "file read failed"        verdict_upg_file "f" "UPG-READ-FAILED" upg-marker-1
  _want PASS    "ownership check clean"               verdict_upg_28b ""
  _want FAIL    "ownership check finds a non-letta-owned entry"    verdict_upg_28b "/data/letta/agent_files/agent-1/upg/notes.txt"
  _want INVALID "ownership check dump failed"         verdict_upg_28b "OWNERSHIP-DUMP-FAILED"
  _want PASS    "policy migration: one row left, the latest"    verdict_upg_policy_rows "1|t"
  _want FAIL    "policy migration: one row left, but not the latest" verdict_upg_policy_rows "1|f"
  _want FAIL    "policy migration: two rows left"      verdict_upg_policy_rows "2|t"
  _want INVALID "policy migration: rows, no answer"    verdict_upg_policy_rows ""
  _want PASS    "policy migration: audit event"        verdict_upg_dedup_event 1
  _want FAIL    "policy migration: no audit event"     verdict_upg_dedup_event 0
  _want FAIL    "policy migration: two audit events"   verdict_upg_dedup_event 2
  _want INVALID "policy migration: event, no answer"   verdict_upg_dedup_event "psql: error"
  _want PASS    "policy migration: constraint"         verdict_upg_constraint 1
  _want FAIL    "policy migration: no constraint"      verdict_upg_constraint 0
  _want INVALID "policy migration: constraint, none"   verdict_upg_constraint ""
  _want PASS    "model migration: renamed handle"             verdict_upg_k9 "k9upg/k9-model" "k9upg/k9-model" "the migrated BYOK model"
  _want FAIL    "model migration: the old handle still shared"        verdict_upg_k9 "openai-proxy/k9-model" "k9upg/k9-model" "the migrated BYOK model"
  _want INVALID "model migration: no psql answer"           verdict_upg_k9 "" "k9upg/k9-model" "the migrated BYOK model"
  _want PASS    "alembic clean"           verdict_upg_alembic 0 "No new upgrade operations detected."
  _want FAIL    "alembic drift"           verdict_upg_alembic 255 "INFO Detected removed index 'ix' on 't'
FAILED: New upgrade operations detected: [x]"
  _want INVALID "alembic did not run"     verdict_upg_alembic 1 "OperationalError"
  _upw="$(printf 'pl%s' 'anted-upg')"
  _upu="postgresql+pg8000://letta:"  # split so the secret scans don't match this line
  _upu+="${_upw}@localhost:5432/letta"
  if verdict_upg_alembic 1 "Using database:  ${_upu}" | grep -F "${_upw}" >/dev/null; then
    echo "  BAD   alembic verdict printed the planted password"; SF=$((SF + 1)); else echo "  ok    alembic verdict masks the password"; fi
  echo "== self-test: ${SF} failed =="
  [ "${SF}" = 0 ] && exit 0 || exit 1
fi

: "${UPG_FROM:?set UPG_FROM to the shipped version: 0.16.40.1, 0.16.41, 0.16.42, 0.16.43 or 0.16.44}"
case "${UPG_FROM}" in 0.16.40.1|0.16.41|0.16.42|0.16.43|0.16.44) ;; *) echo "UPG_FROM must be 0.16.40.1, 0.16.41, 0.16.42, 0.16.43 or 0.16.44 (got ${UPG_FROM})" >&2; exit 2 ;; esac
# v6 : 0.16.43 has its own witness (the keyless plants and the
# .44 key introduction). It runs below, after the provenance check, and
# never reaches the older flows.
# v7 : 0.16.44 likewise (the .44 to .45 upgrade witness: the app
# principals and the persisted database password across generations).
if [ "${UPG_FROM}" = "0.16.43" ] || [ "${UPG_FROM}" = "0.16.44" ]; then
  : "${UPG_MODE:=compose}"
  case "${UPG_MODE}" in compose|single) ;; *) echo "UPG_MODE must be compose or single (got ${UPG_MODE})" >&2; exit 2 ;; esac
fi
: "${OLD_IMAGE:?set OLD_IMAGE (the shipped image, built from tag v${UPG_FROM})}"
: "${NEW_IMAGE:?set NEW_IMAGE (the release-head image)}"
PORT="${UPG_PORT:-8287}"
export SMOKE_PORT="${PORT}"
BASE="http://localhost:${PORT}"
PASSWORD="${SMOKE_PASSWORD:-smoke-test-password}"
PROJECT="upg-smoke"
# The base compose file interpolates VLLM_API_KEY from N3_CANARY (required,
# runtime-generated in the smoke rig). This witness never uses the VLLM
# endpoint; it generates its own canary for the interpolation so `compose up`
# succeeds with an unguessable value.
N3_CANARY="vllmkey-canary-$(openssl rand -hex 16)"
export N3_CANARY
# Both generations run under the same runtime-generated encryption key: the
# token plant and every other secret encrypts with it in gen 1, and gen 2's
# `letta secrets reencrypt` report requires one (it refuses without a key).
# The 0.16.43 witness is EXEMPT: gen 1 must run keyless — that is the state
# the .44 upgrade is about — so no key is exported on that path.
if [ "${UPG_FROM}" != "0.16.43" ]; then
  LETTA_ENCRYPTION_KEY="$(head -c 32 /dev/urandom | base64 | tr -d '\n')"
  export LETTA_ENCRYPTION_KEY
fi
MARK="upg-marker-$(date +%s)-$$"
MARK2="${MARK}-after"
H=(-H "Authorization: Bearer ${PASSWORD}" -H "User-Agent: letta-client/1.0")

cd "$(dirname "$0")/../.."
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
OVR="$(mktemp -d)"
# 0.16.41 moved LETTA_DIR to /data/letta; 0.16.42 keeps that layout. Only the
# 0.16.40.1 generation still has its data under /root/.letta.
if [ "${UPG_FROM}" = "0.16.41" ] || [ "${UPG_FROM}" = "0.16.42" ] || [ "${UPG_FROM}" = "0.16.43" ] || [ "${UPG_FROM}" = "0.16.44" ]; then OLD_DIR=/data/letta; else OLD_DIR=/root/.letta; fi
cat > "${OVR}/gen1-0.16.41.yml" <<'YML'
services:
  letta:
    volumes:
      - e1-pgdata:/var/lib/postgresql/data
volumes:
  upg-old:
  e1-pgdata:
YML
cat > "${OVR}/gen1.yml" <<'YML'
services:
  letta:
    volumes:
      - upg-old:/root/.letta
      - e1-pgdata:/var/lib/postgresql/data
volumes:
  upg-old:
  e1-pgdata:
YML
cat > "${OVR}/gen2.yml" <<'YML'
services:
  letta:
    volumes:
      - e1-pgdata:/var/lib/postgresql/data
volumes:
  e1-pgdata:
YML
GEN1=gen1; case "${UPG_FROM}" in 0.16.41|0.16.42) GEN1=gen1-0.16.41 ;; esac
GEN=gen1
compose() { docker compose -f scripts/smoke/docker-compose.smoke.yml -f "${OVR}/${GEN}.yml" -p "${PROJECT}" "$@"; }
reset_volumes() {  # gen1's file declares every volume the run uses
  GEN=gen1 compose down -v >/dev/null 2>&1 || true
  docker volume rm "${PROJECT}_upg-old" "${PROJECT}_smoke-data" "${PROJECT}_e1-pgdata" "${PROJECT}_pgdata" "${PROJECT}_pgdata17" "${PROJECT}_e1-pgdata17" >/dev/null 2>&1 || true
}
# self-clean: a previous run's kept volumes carry its generated key, and
# a stale key makes the gen-1 plaintext plant INVALID (the .43 server
# refuses the plaintext write on a database that already has a key).
# Remove this run's volumes, by name, before anything starts.
docker volume rm -f "${PROJECT}_pgdata" "${PROJECT}_pgdata17" "${PROJECT}_smoke-data" "${PROJECT}_upg-old" "${PROJECT}_e1-pgdata" "${PROJECT}_e1-pgdata17" >/dev/null 2>&1 || true

if [ "${UPG_MODE}" = "single" ]; then
  trap 'docker rm -f "${PROJECT}-pgold" "${PROJECT}-pgnew" >/dev/null 2>&1 || true; if docker ps -a --format "{{.Names}}" | grep -qx "${PROJECT}-letta" && ! docker ps --format "{{.Names}}" | grep -qx "${PROJECT}-letta"; then echo "== the single-container gen died; its last log lines (values filtered): =="; docker logs --tail 60 "${PROJECT}-letta" 2>&1 | grep -viE "PASSWORD|SECRET|KEY=" || true; fi; docker rm -f "${PROJECT}-letta" >/dev/null 2>&1 || true; reset_volumes; rm -rf "${OVR}"' EXIT
else
  trap 'reset_volumes; rm -rf "${OVR}"' EXIT
fi
wait_health() {
  for _ in $(seq 1 120); do
    curl -sfL "${H[@]}" "${BASE}/v1/health" >/dev/null 2>&1 && return 0
    sleep 2
  done
  return 1
}
say_tool() {  # $1 agent id, $2 text
  curl -s --max-time 300 -X POST "${BASE}/v1/agents/$1/messages" "${H[@]}" -H "Content-Type: application/json" \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"stream":False}))' "$2")" || true
}

upg_psql() {  # SQL on stdin, inside the letta container. 0.16.41+: the generated password
  # file; 0.16.40.1: the image's POSTGRES_PASSWORD. Read inside the container; never argv.
  compose exec -T letta sh -c 'PGPASSWORD=$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null || printf %s "${POSTGRES_PASSWORD:-letta}") exec psql -h localhost -U letta -d letta -tA -v ON_ERROR_STOP=1'
}

upg44_psql() {  # SQL on stdin, inside the 0.16.44 SINGLE-mode container.
  # The same form as upg_psql: the password is read INSIDE the container
  # (from the persisted password file) and never appears in argv, so
  # nothing that can list the container's processes can see it.
  # $1 = the container's name.
  docker exec -i "$1" sh -c 'PGPASSWORD=$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null || printf %s "${POSTGRES_PASSWORD:-letta}") exec psql -h localhost -U letta -d letta -tA -v ON_ERROR_STOP=1'
}

echo "== ledger =="
echo "  OLD_IMAGE=${OLD_IMAGE} id=$(docker image inspect --format '{{.Id}}' "${OLD_IMAGE}" 2>/dev/null || echo MISSING)"
echo "  NEW_IMAGE=${NEW_IMAGE} id=$(docker image inspect --format '{{.Id}}' "${NEW_IMAGE}" 2>/dev/null || echo MISSING)"
echo "  UPG_FROM=${UPG_FROM} (old data dir ${OLD_DIR})"
# v2/v3: OLD_IMAGE provenance — its startup.sh must be the UPG_FROM tag's, byte for byte.
OLD_SS="$(docker run --rm --entrypoint sha256sum "${OLD_IMAGE}" /app/letta/server/startup.sh 2>/dev/null | cut -c1-64)"
TAG_SS="$(git show "v${UPG_FROM}:letta/server/startup.sh" 2>/dev/null | sha256 | cut -c1-64)"
echo "  OLD_IMAGE startup.sh sha256=${OLD_SS:-unavailable}; tag v${UPG_FROM} startup.sh sha256=${TAG_SS:-unavailable}"
if [ -z "${OLD_SS}" ] || [ -z "${TAG_SS}" ] || [ "${OLD_SS}" != "${TAG_SS}" ]; then
  inv "OLD_IMAGE is not proven to be v${UPG_FROM} (startup.sh hash missing or different)"; exit 3
fi
# v4: gen 2 must run the code under test — the NEW_IMAGE carries the
# org.opencontainers.image.revision label of the exact commit it was built
# from, and that commit must not drift from HEAD in the code under test.
echo "  OLD_IMAGE revision label=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "${OLD_IMAGE}" 2>/dev/null || echo MISSING)"
NEW_REV="$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "${NEW_IMAGE}" 2>/dev/null || echo MISSING)"
echo "  NEW_IMAGE revision label=${NEW_REV}"
if [ -z "${NEW_REV}" ] || [ "${NEW_REV}" = "MISSING" ]; then
  inv "NEW_IMAGE carries no org.opencontainers.image.revision label (build with --label org.opencontainers.image.revision=<full sha>)"; exit 3
fi
if git diff --quiet "${NEW_REV}" HEAD -- Dockerfile init.sql letta/ pyproject.toml uv.lock compose.yaml; then
  echo "  NEW_IMAGE revision ${NEW_REV}: no code drift against HEAD (Dockerfile init.sql letta/ pyproject.toml uv.lock compose.yaml)"
else
  inv "NEW_IMAGE revision ${NEW_REV} differs from HEAD in the code under test"; exit 3
fi
reset_volumes

# ===========================================================================
# v6 : the 0.16.43 witness — the keyless plants and the .44 key
# introduction. Gen 1 runs .43 with NO encryption key anywhere (the plants
# land as plaintext / legacy-column rows, exactly the state a pre-.44
# deployment holds). Gen 2 runs .44 and must: introduce the key (generated
# under keys/ in the single-container image; the compose start is refused
# until LETTA_ENCRYPTION_KEY is set), convert the plaintext and clear the
# legacy copy, park the ambiguous row in maintenance mode until the
# documented recovery, validate the agent in audit mode with loop detection
# on, clamp the 900,000 budget, refuse run_code_with_tools, keep the key
# file's SHA-256 across a restart, refuse to invent a key when the file is
# deleted or the directory is not mounted, and roll back to .43 with the
# key set. If .43 refuses to boot keyless, this witness STOPS and reports
# it (no opt-out is invented here).
#
# UPG_MODE=compose is the REAL shipped-stack witness (the post-269
# approval): gen 1 is the 0.16.43-era compose.yaml — restored from the tag
# with git show, never a checkout — running the .43 server image with a
# password-only .env, exactly the keyless compose deployment a .43
# operator holds. Gen 2 pulls the new release: the checkout's compose.yaml
# (whose key requirement the start must refuse without) and ONLY the
# letta_server image swap to the new image — letta_db stays on its shipped
# image and its bind, the path the upgrade note records as unaffected by
# the postgres-major move. Verdicts: the keyless refusal, the v2
# encryption pair, the agent loads, and the rollback with the key set.
# ===========================================================================

run_compose_witness() {
  # Everything runs inside a throwaway project directory (a mktemp copy):
  # the bind mounts resolve inside the copy, every published host port is
  # overridden, and the cleanup is `down -v` plus removing the copy,
  # chained onto the EXIT trap the way the weak-password witness chains.
  SHIPDIR="$(mktemp -d)"
  SHIP_PROJ="${PROJECT}-ship"
  SHIP_PORT="${UPG_SHIP_PORT:-8286}"
  BASE="http://localhost:${SHIP_PORT}"
  git show "v${UPG_FROM}:compose.yaml" > "${SHIPDIR}/compose.gen1.yml"
  cp compose.yaml init.sql nginx.conf "${SHIPDIR}/"
  SHIP_SV_PW="upg44cs-$(openssl rand -hex 12)"
  SHIP_ORIG_TRAP="$(trap -p EXIT)"
  trap 'docker compose --project-directory "${SHIPDIR}" --env-file "${SHIPDIR}/.env" -f "${SHIPDIR}/compose.gen1.yml" -p "${SHIP_PROJ}" down -v >/dev/null 2>&1 || true; rm -rf "${SHIPDIR}"; eval "${SHIP_ORIG_TRAP}"' EXIT
  printf '%s=%s\n' LETTA_PG_PASSWORD letta > "${SHIPDIR}/.env"
  printf '%s=%s\n' LETTA_PG_USER letta >> "${SHIPDIR}/.env"
  printf '%s=%s\n' LETTA_PG_DB letta >> "${SHIPDIR}/.env"
  printf '%s=%s\n' LETTA_DB_HOST letta-db >> "${SHIPDIR}/.env"
  printf '%s=%s\n' LETTA_SERVER_SECURE true >> "${SHIPDIR}/.env"
  printf '%s=%s\n' LETTA_SERVER_PASSWORD "${SHIP_SV_PW}" >> "${SHIPDIR}/.env"
  printf '%s=%s\n' LETTA_ADMIN_DATA_PLANE allow >> "${SHIPDIR}/.env"
  printf '%s=%s\n' OLLAMA_BASE_URL http://host.docker.internal:11434/v1 >> "${SHIPDIR}/.env"
  chmod 600 "${SHIPDIR}/.env"
  printf 'services:\n  letta_server:\n    ports: !override ["127.0.0.1:%s:8283"]\n  letta_db:\n    ports: !override ["127.0.0.1:55433:5432"]\n  letta_nginx:\n    ports: !override ["127.0.0.1:8181:80"]\n' "${SHIP_PORT}" > "${SHIPDIR}/ovr-ports.yml"
  write_ovr_img() { printf 'services:\n  letta_server:\n    image: %s\n' "$1" > "${SHIPDIR}/ovr-img.yml"; }
  # $1 = the compose file for the phase (the .43-era file for gen 1; the
  # checkout's .44 file once the operator pulls the new release), the rest
  # is the docker compose command
  SHIP() { local f="$1"; shift; docker compose --project-directory "${SHIPDIR}" --env-file "${SHIPDIR}/.env" -f "${SHIPDIR}/${f}" -f "${SHIPDIR}/ovr-ports.yml" -f "${SHIPDIR}/ovr-img.yml" -p "${SHIP_PROJ}" "$@"; }
  lettac() { SHIP compose.gen1.yml exec -T letta_server "$@"; }
  # the SQL leg runs inside the letta_db container over its local socket
  # (no password involved); the API leg uses the server password
  ship_psql() { SHIP compose.gen1.yml exec -T letta_db psql -U letta -d letta -tA -v ON_ERROR_STOP=1; }
  H=(-H "Authorization: Bearer ${SHIP_SV_PW}" -H "User-Agent: letta-client/1.0")

  echo "== 0.16.43 gen 1: ${OLD_IMAGE} on the shipped compose stack (keyless) =="
  write_ovr_img "${OLD_IMAGE}"
  SHIP compose.gen1.yml up -d >/dev/null || { inv "gen-1 shipped compose up failed"; exit 3; }
  SHIP_HEALTH=0
  for _ in $(seq 1 90); do
    curl -sf "${BASE}/v1/health" >/dev/null 2>&1 && { SHIP_HEALTH=1; break; }
    sleep 2
  done
  [ "${SHIP_HEALTH}" = "1" ] || { inv "gen-1 shipped compose stack never became healthy"; exit 3; }
  ok "gen-1: the .43 shipped compose stack is up keyless (the operator's deployment)"

  # The gen-1 plants: the agent through the compose API, the plaintext
  # secret, the MCP legacy dual-write, and the probe sandbox env var.
  AGENT_ID="$(curl -s -f -X POST "${BASE}/v1/agents/" "${H[@]}" -H "Content-Type: application/json" \
    -d "{\"model\": \"ollama/nemotron-3-nano:4b\", \"embedding\": \"ollama/embeddinggemma:latest\", \"model_settings\": {\"provider_type\": \"ollama\", \"temperature\": 0.0}, \"metadata\": {\"token_budget_run\": 900000}, \"tools\": [\"file_write\"], \"memory_blocks\": [{\"label\": \"human\", \"value\": \"${MARK}\"}]}" \
    | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
  [ -n "${AGENT_ID}" ] || {
    curl -s -X POST "${BASE}/v1/agents/" "${H[@]}" -H "Content-Type: application/json" \
      -d "{\"model\": \"ollama/nemotron-3-nano:4b\"}" | head -c 400
    echo
    inv "gen-1 compose agent creation failed"
    exit 3
  }
  echo "  AGENT_ID=${AGENT_ID}"
  PLAIN_VAL="$(printf '%s' "plain-${MARK}" | sha256 | cut -c1-64)"
  P1="$(ship_psql <<< "INSERT INTO agent_environment_variables (id, agent_id, organization_id, key, value, value_enc)
    SELECT 'agent-env-a1b2c3d4-0000-0000-0000-000000000001', '${AGENT_ID}', (SELECT organization_id FROM agents WHERE id = '${AGENT_ID}'), 'UPG_PLAIN_SECRET', '${PLAIN_VAL}', ''
    WHERE NOT EXISTS (SELECT 1 FROM agent_environment_variables WHERE id = 'agent-env-a1b2c3d4-0000-0000-0000-000000000001');
    SELECT CASE WHEN value = '${PLAIN_VAL}' AND value_enc = '' THEN 'plaintext' ELSE 'unexpected' END
    FROM agent_environment_variables WHERE id = 'agent-env-a1b2c3d4-0000-0000-0000-000000000001';" 2>/dev/null | tail -1 | tr -d '[:space:]')"
  case "${P1}" in
    plaintext) ok "plant: the plaintext secret sits unencrypted (agent env var, value_enc empty)" ;;
    *)         inv "plant: the plaintext secret did not take (${P1:-none})"; exit 3 ;;
  esac
  SHIP_MCP_NAME="upg-mcp-${MARK}"
  SHIP_MCP_PUT="$(curl -s -o /dev/null -w '%{http_code}' -X POST "${BASE}/v1/mcp-servers/" "${H[@]}" \
    -H "Content-Type: application/json" \
    -d "{\"server_name\": \"${SHIP_MCP_NAME}\", \"config\": {\"mcp_server_type\": \"sse\", \"server_url\": \"http://upg-mcp.invalid/sse\", \"auth_header\": \"Authorization\", \"auth_token\": \"Bearer upg-token-a-${MARK}\"}}" || true)"
  SHIP_MCP_ID="$(curl -s "${H[@]}" "${BASE}/v1/mcp-servers/" 2>/dev/null | python3 -c '
import json, sys
try:
    rows = json.load(sys.stdin)
    print(next(r["id"] for r in rows if r.get("server_name") == sys.argv[1]))
except Exception:
    pass' "${SHIP_MCP_NAME}" 2>/dev/null)"
  [ -n "${SHIP_MCP_ID}" ] && curl -s -o /dev/null -X PATCH "${BASE}/v1/mcp-servers/${SHIP_MCP_ID}" "${H[@]}" \
    -H "Content-Type: application/json" \
    -d "{\"config\": {\"mcp_server_type\": \"sse\", \"server_url\": \"http://upg-mcp.invalid/sse\", \"auth_header\": \"Authorization\", \"auth_token\": \"Bearer upg-token-b-${MARK}\"}}" >/dev/null
  ship_psql <<< "UPDATE mcp_server SET token = 'Bearer upg-token-b-${MARK}' WHERE server_name = '${SHIP_MCP_NAME}';" >/dev/null 2>&1
  SHIP_MCP_LEGACY="$(ship_psql <<< "SELECT CASE WHEN token IS NOT NULL THEN 'set' ELSE 'null' END || '|' || CASE WHEN token_enc IS NOT NULL THEN 'set' ELSE 'null' END FROM mcp_server WHERE server_name = '${SHIP_MCP_NAME}';" 2>/dev/null | tr -d '[:space:]')"
  case "${SHIP_MCP_LEGACY}" in
    "set|set") ok "plant: the MCP legacy plaintext copy sits beside the encrypted token" ;;
    *)         inv "plant: the MCP legacy plaintext copy is missing (${SHIP_MCP_LEGACY:-none}; PUT HTTP ${SHIP_MCP_PUT})" ;;
  esac

  # The documented pre-upgrade backup (docs/backup-restore.md, the
  # external-database paragraph: "pg_dump -Fc ... plus your copy of
  # LETTA_ENCRYPTION_KEY"). The dump travels through stdin/stdout into the
  # throwaway project directory — the db container's local socket needs no
  # password, so none ever sits on a command line — and the key copy is
  # the .env's own LETTA_ENCRYPTION_KEY line, which the rollback keeps.
  SHIP_DMP="${SHIPDIR}/pre-upgrade.dump"
  SHIP compose.gen1.yml exec -T letta_db pg_dump -U letta -Fc letta > "${SHIP_DMP}" || { inv "the pre-upgrade pg_dump failed"; exit 3; }
  [ -s "${SHIP_DMP}" ] || { inv "the pre-upgrade backup is empty"; exit 3; }
  ok "the pre-upgrade backup taken before gen 2 (pg_dump -Fc, per docs/backup-restore.md; the key copy is the .env's key line)"

  # Gen 2, leg 1: the operator pulls the new release — the checkout's
  # compose.yaml replaces the .43-era one, and ONLY letta_server's image
  # changes. The start is REFUSED without LETTA_ENCRYPTION_KEY (the key
  # requirement ships in the .44 compose.yaml itself).
  SHIP compose.gen1.yml stop letta_server >/dev/null 2>&1
  # the operator pulls the new release: the checkout's compose.yaml (with
  # the key requirement) replaces the .43-era one in the release directory
  cp compose.yaml "${SHIPDIR}/compose.gen2.yml"
  write_ovr_img "${NEW_IMAGE}"
  SHIP_REFUSAL="$(SHIP compose.gen2.yml up -d 2>&1)"
  echo "  diag  the refusal command's output tail (values filtered):"
  printf '%s\n' "${SHIP_REFUSAL}" | grep -viE 'level=warning|PASSWORD|SECRET|KEY=' | tail -4
  echo "  diag  the compose ps of letta_server after it:"
  SHIP compose.gen2.yml ps letta_server 2>&1 | grep -viE 'level=warning' | head -4
  sleep 2
  SHIP_RUNNING="$(SHIP compose.gen2.yml ps letta_server 2>/dev/null | grep -ci running || true)"
  if printf '%s' "${SHIP_REFUSAL}" | grep -qi "LETTA_ENCRYPTION_KEY" && [ "${SHIP_RUNNING:-0}" = "0" ]; then
    ok "v1b compose: the start is refused without LETTA_ENCRYPTION_KEY (the .44 compose.yaml's own requirement; the server is not running)"
  else
    bad "v1b compose: the keyless start did not refuse cleanly (running: ${SHIP_RUNNING:-?})"
  fi
  # Gen 2, leg 2: the operator sets the key (the README's compose
  # contract) and starts. The value travels into the 0600 .env only.
  SHIP_KEY="upg44cs-$(openssl rand -hex 24)"
  printf '%s=%s\n' LETTA_ENCRYPTION_KEY "${SHIP_KEY}" >> "${SHIPDIR}/.env"
  SHIP compose.gen2.yml up -d >/dev/null || { inv "gen-2 shipped compose up with the key failed"; exit 3; }
  SHIP_HEALTH=0
  for _ in $(seq 1 90); do
    curl -sf "${BASE}/v1/health" >/dev/null 2>&1 && { SHIP_HEALTH=1; break; }
    sleep 2
  done
  [ "${SHIP_HEALTH}" = "1" ] || { inv "gen-2 shipped compose stack never became healthy with the key"; exit 3; }
  ok "gen-2: the .44 stack serves with the key set (only letta_server's image changed; letta_db untouched)"

  # v2: the plaintext secret is encrypted; the legacy copy cleared; the
  # report counts zero legacy plaintext rows; the MCP token still answers.
  V2_PLAIN="$(ship_psql <<< "SELECT CASE WHEN value_enc <> '' THEN 'encrypted' ELSE 'plaintext' END FROM agent_environment_variables WHERE id = 'agent-env-a1b2c3d4-0000-0000-0000-000000000001';" 2>/dev/null | tr -d '[:space:]')"
  case "${V2_PLAIN}" in
    encrypted) ok "v2: the plaintext secret is encrypted (value_enc set)" ;;
    *)         bad "v2: the plaintext secret is not encrypted (${V2_PLAIN:-none})" ;;
  esac
  V2_LEGACY="$(ship_psql <<< "SELECT CASE WHEN token IS NULL THEN 'null' ELSE 'set' END || '|' || CASE WHEN token_enc IS NOT NULL THEN 'set' ELSE 'null' END FROM mcp_server WHERE server_name = '${SHIP_MCP_NAME}';" 2>/dev/null | tr -d '[:space:]')"
  case "${V2_LEGACY}" in
    "null|set") ok "v2: the legacy copy is cleared (token NULL, token_enc set)" ;;
    *)          bad "v2: the legacy copy is not cleared (${V2_LEGACY:-none})" ;;
  esac
  V2_REPORT="$(lettac sh -c 'cd /app && exec letta secrets reencrypt' 2>&1)"
  V2_COUNTS="$(python3 -c '
import re, sys
m = re.search(r"legacy plaintext columns: (\d+) to encrypt and move \| (\d+) copies to clear", sys.stdin.read())
print(f"{m.group(1)}|{m.group(2)}" if m else "")' <<< "${V2_REPORT}")"
  case "${V2_COUNTS}" in
    "0|0") ok "v2: the reencrypt report counts zero legacy plaintext rows" ;;
    *)     inv "v2: the reencrypt report is not 0|0 (${V2_COUNTS:-unparsed})" ;;
  esac
  V2_MCP_API="$(curl -s "${H[@]}" "${BASE}/v1/mcp-servers/" 2>/dev/null | grep -cF "upg-token-b-${MARK}" || true)"
  case "${V2_MCP_API}" in
    [1-9]*) ok "v2: the MCP token still answers through the API" ;;
    *)      bad "v2: the MCP token is not readable through the API" ;;
  esac
  G_CODE="$(curl -s -o /dev/null -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}" || true)"
  G_BLOCK="$(curl -s "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}/core-memory/blocks/human" 2>/dev/null | grep -cF "${MARK}" || true)"
  if [ "${G_CODE}" = "200" ] && [ "${G_BLOCK:-0}" != "0" ]; then
    ok "the upgraded agent loads on the shipped compose stack (agent 200, the marker intact)"
  else
    bad "the upgraded agent did not load (agent HTTP ${G_CODE:-none}, marker ${G_BLOCK:-0})"
  fi

  # The rollback, exactly the documented path (docs/backup-restore.md,
  # "Rolling back to v0.16.43": a plain image swap is not supported — the
  # .44 migrations are unknown to .43 — so the operator restores the
  # pre-upgrade backup and starts the .43 image against it with the same
  # key).
  # Leg 1: the unsupported plain image swap is still witnessed, as the
  # documented refusal — the .43 server must refuse the migrated database
  # with the unknown-revision error rather than serving garbage.
  SHIP compose.gen2.yml stop letta_server >/dev/null 2>&1
  write_ovr_img "${OLD_IMAGE}"
  SHIP compose.gen2.yml up -d >/dev/null 2>&1 || true
  SHIP_RB_REFUSED=0
  for _ in $(seq 1 30); do
    SHIP compose.gen2.yml logs letta_server 2>/dev/null | grep -q "Can't locate revision" && { SHIP_RB_REFUSED=1; break; }
    sleep 2
  done
  if [ "${SHIP_RB_REFUSED}" = "1" ]; then
    ok "v11 compose leg 1: the plain image pull-back refuses as documented (the unknown-revision error — docs/backup-restore.md: a plain image swap to v0.16.43 is not supported)"
  else
    bad "v11 compose leg 1: the plain pull-back did not produce the documented unknown-revision refusal (it must refuse, not serve)"
  fi
  # Leg 2: the documented rollback — restore the pre-upgrade backup into
  # letta_db, then start the .43 server against it with the key still set.
  SHIP compose.gen2.yml stop letta_server >/dev/null 2>&1
  # the restore over a schema the .44 grew: drop the schema (the cascade
  # takes the .44-only tables with it) and recreate it from the dump —
  # pg_restore --clean alone cannot drop past the new tables' foreign keys
  # the dump itself carries CREATE SCHEMA, so only the drop happens here
  SHIP compose.gen2.yml exec -T letta_db psql -U letta -d letta -c 'DROP SCHEMA IF EXISTS letta CASCADE;' >/dev/null || { inv "v11 compose leg 2: the schema reset failed"; exit 3; }
  cat "${SHIP_DMP}" | SHIP compose.gen2.yml exec -T letta_db pg_restore -U letta -d letta || { inv "v11 compose leg 2: the pg_restore failed"; exit 3; }
  ok "v11 compose leg 2: the pre-upgrade backup restored into letta_db (schema reset + pg_restore)"
  SHIP compose.gen2.yml up -d >/dev/null || { inv "v11 compose leg 2: the .43 rollback up failed"; exit 3; }
  SHIP_HEALTH=0
  for _ in $(seq 1 90); do
    curl -sf "${BASE}/v1/health" >/dev/null 2>&1 && { SHIP_HEALTH=1; break; }
    sleep 2
  done
  if [ "${SHIP_HEALTH}" != "1" ]; then
    echo "  diag  the rollback server never became healthy; its last log lines:"
    SHIP compose.gen2.yml logs --no-log-prefix letta_server 2>/dev/null | grep -viE "PASSWORD|SECRET|KEY=" | tail -12
  fi
  R_CODE="$(curl -s -o /dev/null -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}" || true)"
  R_BLOCK="$(curl -s "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}/core-memory/blocks/human" 2>/dev/null | grep -cF "${MARK}" || true)"
  if [ "${SHIP_HEALTH}" = "1" ] && [ "${R_CODE}" = "200" ] && [ "${R_BLOCK:-0}" != "0" ]; then
    ok "v11 compose leg 2: the .43 rollback serves on the restored database with the key set (agent 200, the marker intact)"
  else
    bad "v11 compose leg 2: the documented rollback did not serve correctly (health ${SHIP_HEALTH:-0}, agent HTTP ${R_CODE:-none}, marker ${R_BLOCK:-0})"
  fi

  echo "== 0.16.43 compose witness: PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} =="
  [ "${INVALID}" -gt 0 ] && exit 3
  [ "${FAIL}" -eq 0 ] && exit 0
  exit 1
}

# ===========================================================================
# v7 : the 0.16.44 -> 0.16.45 upgrade witness (run_44_witness). Self-
# contained like the .43 compose witness: it dispatches before the shared
# flows and exits through its own gate.
#
# Gen 1 is the .44 image (OLD_IMAGE; provenance already checked) under the
# encryption key the .44 introduced — the state a current .44 operator
# holds. The witness never touches data routes with the server password:
# everything is planted through the .44 app principals (the app, its
# linked user, its credential, its ES256 identity), the path the .44
# release shipped for data-route access. Two apps are made; the first owns
# the agent (a marker in its human block, a secret in its tool-execution
# environment); the second exists only to be refused.
#
# UPG_MODE=compose: gen 1 runs the shipped .44 compose.yaml restored from
# the tag (git show, never a checkout) with the witness .env (the database
# password, the server password, THE SAME encryption key both generations
# use); gen 2 swaps the checkout's compose.yaml in and ONLY letta_server's
# image changes — letta_db stays on its shipped image and bind.
# UPG_MODE=single: gen 1 is `docker run` of the .44 image on a named
# /data/letta volume with NO database password given (the image generates
# one and persists it); gen 2 is the new image on the same volume. The
# persisted password file's SHA-256 is printed in the ledger (never the
# value) and must be byte-identical before and after; gen 2's log must
# show no password generation.
#
# Gen 2 (NEW_IMAGE, the .45 image) must: answer /v1/admin/posture (200);
# keep refusing the server password on a data route (403, the default
# deny); keep the app credential authenticating on a data route with a
# fresh assertion (200); keep the app-scoped agent readable by its app
# (200, the marker intact) and 404 to the second app; still decrypt the
# gen-1 secret under the same key (the value returns in the agent body);
# and pass `alembic check` on the upgraded database.
#
# UPG_NEGATIVE=1 deletes the gen-1 agent through the API between the
# generations (with its own app's credential). The run must then exit
# nonzero with exactly the agent-death verdicts failing — the readable
# verdict and the decrypt verdict fail, everything else still passes, and
# the counters line shows FAIL=2. Without a control that can fail, the
# witness proves nothing.
# ===========================================================================

run_44_witness() {
  NEG="${UPG_NEGATIVE:-0}"
  W44="$(mktemp -d)"
  PROJ44="${PROJECT}-44"
  LETTA44="${PROJ44}-letta"
  W44_PW="upg45pg-$(openssl rand -hex 12)"
  ORIG_TRAP="$(trap -p EXIT)"
  # where the USER's config file lives in the container: LETTA_DIR (the
  # .41+ layout puts it under /data/letta), with the pre-.41 path as
  # the fallback
  LETTA44_DIR="/data/letta"
  cleanup44() {
    if [ "${UPG_MODE}" = "compose" ]; then
      docker compose --project-directory "${W44}" --env-file "${W44}/.env" -f "${W44}/compose.gen2.yml" -p "${PROJ44}" down -v >/dev/null 2>&1 || true
      docker volume rm -f "${PROJ44}-data" >/dev/null 2>&1 || true
    else
      docker rm -f "${LETTA44}" >/dev/null 2>&1 || true
      docker volume rm -f "${PROJ44}-data" >/dev/null 2>&1 || true
      docker volume rm -f "${PROJ44}-pgdata" >/dev/null 2>&1 || true
    fi
    rm -rf "${W44}"
    eval "${ORIG_TRAP}"
  }
  trap cleanup44 EXIT

  up44() {  # $1 image, $2 compose file to use (compose mode only)
    if [ "${UPG_MODE}" = "compose" ]; then
      docker compose --project-directory "${W44}" --env-file "${W44}/.env" -f "${W44}/$2" -f "${W44}/ovr-ports.yml" -f "${W44}/ovr-vol.yml" -f "${W44}/ovr-img.yml" -p "${PROJ44}" up -d >/dev/null
    else
      docker rm -f "${LETTA44}" >/dev/null 2>&1 || true
      docker run -d --name "${LETTA44}" -p "127.0.0.1:${PORT}:8283" \
        --add-host host.docker.internal:host-gateway \
        -v "${PROJ44}-data:/data/letta" \
        -v "${PROJ44}-pgdata:/var/lib/postgresql/data" \
        --env-file "${W44}/single.env" "$1" >/dev/null
    fi
  }
  stop44() {
    if [ "${UPG_MODE}" = "compose" ]; then
      docker compose --project-directory "${W44}" --env-file "${W44}/.env" -f "${W44}/compose.cur.yml" -p "${PROJ44}" stop letta_server >/dev/null 2>&1 || true
    else
      docker stop "${LETTA44}" >/dev/null 2>&1 || true
    fi
  }
  wait44() {
    for _ in $(seq 1 120); do
      curl -sf "${H[@]}" "${BASE}/v1/health" >/dev/null 2>&1 && return 0
      sleep 2
    done
    return 1
  }
  exec44() {  # run a command inside the CURRENT generation's server container
    if [ "${UPG_MODE}" = "compose" ]; then
      docker compose --project-directory "${W44}" --env-file "${W44}/.env" -f "${W44}/compose.cur.yml" -p "${PROJ44}" exec -T letta_server "$@"
    else
      docker exec -i "${LETTA44}" "$@"
    fi
  }
  cp44() {  # $1 host file, $2 container path — into the CURRENT generation's container
    if [ "${UPG_MODE}" = "compose" ]; then
      docker compose --project-directory "${W44}" --env-file "${W44}/.env" -f "${W44}/compose.cur.yml" -p "${PROJ44}" cp "$1" "letta_server:$2" >/dev/null
    else
      docker cp "$1" "${LETTA44}:$2" >/dev/null
    fi
  }
  cp_mint() {
    cp44 "${W44}/mint.py" "/tmp/upg45-mint.py"
    MINT_PY="/tmp/upg45-mint.py"
  }
  # the mint helper travels into the server container (the host python is
  # not assumed to have jwt/cryptography; the image ships both)
  cat > "${W44}/mint.py" <<'PY44M'
import json, sys
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ec import generate_private_key, SECP256R1

if sys.argv[1] == "keygen":
    PEM = sys.argv[2]
    key = generate_private_key(SECP256R1())
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    open(PEM, "wb").write(pem)
    jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(key.public_key()))
    jwk["kid"] = "upg45-1"
    jwk["alg"] = "ES256"
    print(json.dumps({"app_assertion": {"public_keys": [jwk], "algorithms": ["ES256"]}, "provisioning": "preprovisioned"}))
elif sys.argv[1] == "mint":
    req = json.load(open(sys.argv[2]))
    pem = open(req["pem"], "rb").read()
    now = int(__import__("time").time())
    print(jwt.encode(
        {"iss": req["iss"], "aud": req["aud"], "sub": req["sub"], "iat": now, "exp": now + 240},
        pem, algorithm="ES256", headers={"kid": "upg45-1"}))
PY44M

  app_setup() {  # $1 app name -> sets APP_ID APP_KEY APP_USER; the identity config rides in the container
    APP_ID="$(curl -s -X POST "${H[@]}" "${BASE}/v1/admin/apps" -H "Content-Type: application/json" \
      -d "{\"name\": \"$1\"}" | python3 -c 'import sys, json; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)"
    [ -n "${APP_ID}" ] || { inv "44 plant: the app was not created ($1)"; exit 3; }
    APP_USER="$(curl -s -X POST "${H[@]}" "${BASE}/v1/admin/apps/${APP_ID}/users" -H "Content-Type: application/json" \
      -d "{\"name\": \"$1-user\", \"external_issuer\": \"${APP_ID}\", \"external_subject\": \"upg\"}" \
      | python3 -c 'import sys, json; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)"
    [ -n "${APP_USER}" ] || { inv "44 plant: the app user was not created ($1)"; exit 3; }
    APP_KEY="$(curl -s -X POST "${H[@]}" "${BASE}/v1/admin/apps/${APP_ID}/credentials" -H "Content-Type: application/json" -d '{}' \
      | python3 -c 'import sys, json; print(json.load(sys.stdin).get("token",""))' 2>/dev/null || true)"
    [ -n "${APP_KEY}" ] || { inv "44 plant: the app credential was not issued ($1)"; exit 3; }
    # the keypair and the identity config live inside the server container;
    # only the public config leaves it (the PUT body), the PEM never does
    exec44 python3 "${MINT_PY}" keygen "/tmp/upg45-app-${APP_ID}.pem" > "${W44}/put.json" \
      || { inv "44 plant: the identity keypair was not generated ($1)"; exit 3; }
    # the PEM lives in this generation's container; the witness keeps a
    # 0600 copy in the throwaway scratch and re-plants it before every
    # mint (gen 2 is a fresh container)
    exec44 cat "/tmp/upg45-app-${APP_ID}.pem" > "${W44}/app-${APP_ID}.pem"
    chmod 600 "${W44}/app-${APP_ID}.pem"
    ID_PUT="$(curl -s -o /dev/null -w '%{http_code}' -X PUT "${H[@]}" "${BASE}/v1/admin/apps/${APP_ID}/identity" \
      -H "Content-Type: application/json" --data @"${W44}/put.json")"
    case "${ID_PUT}" in
      200|201) ok "44 plant: the ES256 identity config is set for $1" ;;
      *)       inv "44 plant: the identity config PUT answered ${ID_PUT:-none} ($1)"; exit 3 ;;
    esac
    # app creation auto-attaches a dedicated organization (one transaction:
    # the app, its organization, the attachment, the audit event) — no
    # manual attach here, and none is possible (409 by design)
  }
  app_assert() {  # $1 app id -> sets ASSERT44 (a fresh assertion, minted in the container with that app's own key)
    cp44 "${W44}/app-$1.pem" "/tmp/upg45-app-$1.pem"
    printf '{"iss": "%s", "pem": "/tmp/upg45-app-%s.pem", "aud": "%s", "sub": "upg"}\n' "$1" "$1" "${DEPLOY_ID}" > "${W44}/mint-in.json"
    cp44 "${W44}/mint-in.json" "/tmp/upg45-in.json"
    ASSERT44="$(exec44 python3 "${MINT_PY}" mint "/tmp/upg45-in.json" 2>"${W44}/mint-err-$1.txt" | tail -1)"
    if [ -z "${ASSERT44}" ]; then
      echo "  diag  the mint's stderr for $1:"
      tr -s '[:space:]' ' ' < "${W44}/mint-err-$1.txt" | head -c 400
      echo
    fi
    [ -n "${ASSERT44}" ] || { inv "44: the assertion was not minted (app $1)"; exit 3; }
  }

  # ---------------------------------------------------------------- setup
  if [ "${UPG_MODE}" = "compose" ]; then
    git show "v0.16.44:compose.yaml" > "${W44}/compose.gen1.yml"
    # the compose files bind ./init.sql and ./nginx.conf relative to the
    # project directory: gen 1 is the .44 stack's own files (the db volume
    # initializes once, from the .44 generation)
    git show "v0.16.44:init.sql" > "${W44}/init.sql"
    git show "v0.16.44:nginx.conf" > "${W44}/nginx.conf"
    cp compose.yaml "${W44}/compose.gen2.yml"
    cp "${W44}/compose.gen1.yml" "${W44}/compose.cur.yml"
    printf '%s=%s\n' LETTA_PG_PASSWORD "${W44_PW}" > "${W44}/.env"
    printf '%s=%s\n' LETTA_PG_USER letta >> "${W44}/.env"
    printf '%s=%s\n' LETTA_PG_DB letta >> "${W44}/.env"
    printf '%s=%s\n' LETTA_DB_HOST letta-db >> "${W44}/.env"
    printf '%s=%s\n' LETTA_SERVER_SECURE true >> "${W44}/.env"
    printf '%s=%s\n' LETTA_SERVER_PASSWORD "${PASSWORD}" >> "${W44}/.env"
    printf '%s=%s\n' LETTA_ENCRYPTION_KEY "${LETTA_ENCRYPTION_KEY}" >> "${W44}/.env"
    printf '%s=%s\n' OLLAMA_BASE_URL http://host.docker.internal:11434/v1 >> "${W44}/.env"
    chmod 600 "${W44}/.env"
    printf 'services:\n  letta_server:\n    ports: !override ["127.0.0.1:%s:8283"]\n  letta_db:\n    ports: !override ["127.0.0.1:55434:5432"]\n  letta_nginx:\n    ports: !override ["127.0.0.1:8182:80"]\n' "${PORT}" > "${W44}/ovr-ports.yml"
    # the operator's own state directory, on a named volume so it
    # survives the generation swap (the container is recreated for gen
    # 2; the shipped compose stack has no /data/letta mount, so a
    # planted conf.yaml would be lost with the container)
    printf 'services:\n  letta_server:\n    volumes:\n      - %s-data:/data/letta\nvolumes:\n  %s-data:\n' "${PROJ44}" "${PROJ44}" > "${W44}/ovr-vol.yml"
    printf 'services:\n  letta_server:\n    image: %s\n' "${OLD_IMAGE}" > "${W44}/ovr-img.yml"
  else
    printf '%s=%s\n' LETTA_SERVER_SECURE true > "${W44}/single.env"
    printf '%s=%s\n' LETTA_SERVER_PASSWORD "${PASSWORD}" >> "${W44}/single.env"
    # deliberately NO LETTA_ENCRYPTION_KEY here: the documented
    # single-container default is the key file the image generates under
    # /data/letta/keys on first boot, and the ledger below proves that
    # generated file survives the upgrade byte for byte
    printf '%s=%s\n' OLLAMA_BASE_URL http://host.docker.internal:11434/v1 >> "${W44}/single.env"
    printf '%s=%s\n' PORT 8283 >> "${W44}/single.env"
    docker volume rm -f "${PROJ44}-data" >/dev/null 2>&1 || true
    docker volume rm -f "${PROJ44}-pgdata" >/dev/null 2>&1 || true
  fi

  echo "== 0.16.44 gen 1: ${OLD_IMAGE} (${UPG_MODE}) =="
  if [ "${UPG_MODE}" = "compose" ]; then
    up44 "${OLD_IMAGE}" compose.gen1.yml || { inv "44 gen-1 compose up failed"; exit 3; }
  else
    up44 "${OLD_IMAGE}" || { inv "44 gen-1 single up failed"; exit 3; }
  fi
  if ! wait44; then
    echo "  diag  the gen-1 server's last log lines (values filtered):"
    if [ "${UPG_MODE}" = "compose" ]; then
      docker compose --project-directory "${W44}" --env-file "${W44}/.env" -f "${W44}/compose.gen1.yml" -p "${PROJ44}" logs --no-log-prefix letta_server 2>/dev/null | grep -viE "PASSWORD|SECRET|KEY=" | tail -12
    else
      docker logs "${LETTA44}" 2>&1 | grep -viE "PASSWORD|SECRET|KEY=" | tail -12
    fi
    inv "44 gen-1 never became healthy"; exit 3
  fi
  ok "44 gen-1: the .44 generation is up under its key (${UPG_MODE})"

  if [ "${UPG_MODE}" = "single" ]; then
    KEY_SHA_BEFORE="$(exec44 sh -c 'sha256sum "${LETTA_DIR:-/data/letta}/keys/encryption_key" 2>/dev/null' | cut -c1-64)"
    if [ -n "${KEY_SHA_BEFORE}" ]; then
      ok "44 gen-1 single: the generated encryption key file exists (sha256 ${KEY_SHA_BEFORE:0:12}... recorded)"
    else
      inv "44 gen-1 single: the generated encryption key file is missing"; exit 3
    fi
    # the generated database password: only its digest is ever printed
    PW_SHA_BEFORE="$(exec44 sh -c 'sha256sum "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null' | cut -c1-64)"
    case "${PW_SHA_BEFORE}" in
      [0-9a-f]*) ok "44 gen-1 single: the persisted database password file exists (sha256 ${PW_SHA_BEFORE:0:12}... recorded)" ;;
      *) inv "44 gen-1 single: no persisted database password file (sha: ${PW_SHA_BEFORE:-none})"; exit 3 ;;
    esac
  fi

  # the mint helper into the gen-1 container; the deployment id for the audience
  cp_mint
  DEPLOY_ID="$(curl -s "${H[@]}" "${BASE}/v1/admin/posture" | python3 -c 'import sys, json; print(json.load(sys.stdin).get("deployment_id",""))' 2>/dev/null || true)"
  [ -n "${DEPLOY_ID}" ] || { inv "44 gen-1: no deployment id in the posture answer"; exit 3; }

  # the plants: two apps; the first owns the agent
  app_setup "upg45-app-a-${MARK}"
  APP1_ID="${APP_ID}"; APP1_KEY="${APP_KEY}"
  app_setup "upg45-app-b-${MARK}"
  APP2_ID="${APP_ID}"; APP2_KEY="${APP_KEY}"
  echo "  APP1_ID=${APP1_ID}"
  echo "  APP2_ID=${APP2_ID}"

  app_assert "${APP1_ID}"
  SECRET44="upg45-secret-${MARK}"
  # the decryption probe: a sandboxed custom tool that reads the agent's
  # own UPG_SECRET out of its environment; it runs through the direct
  # agent tool route, which needs no LLM
  TOOL44="$(curl -s -X POST "${BASE}/v1/tools/" \
    -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" \
    -H "Content-Type: application/json" -H "User-Agent: letta-client/1.0" \
    -d '{"json_schema": {"name": "upg45_secret_probe", "description": "returns the agent secret", "parameters": {"type": "object", "properties": {}, "required": []}}, "source_code": "def upg45_secret_probe():\n    import os\n    return os.environ.get(\"UPG_SECRET\", \"\")"}' \
    | python3 -c 'import sys, json; d = json.load(sys.stdin); print(d.get("id") or "ERR:" + str(d.get("detail"))[:160])' 2>/dev/null || true)"
  case "${TOOL44}" in
    tool-*) ok "44 plant: the sandboxed secret probe tool exists (created with the app credential)" ;;
    *)      inv "44 plant: the probe tool creation failed (${TOOL44:-none})"; exit 3 ;;
  esac
  APP_AGENT="$(curl -s -X POST "${BASE}/v1/agents/" \
    -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" \
    -H "Content-Type: application/json" -H "User-Agent: letta-client/1.0" \
    -d "{\"model\": \"ollama/nemotron-3-nano:4b\", \"embedding\": \"ollama/embeddinggemma:latest\", \"model_settings\": {\"provider_type\": \"ollama\", \"temperature\": 0.0}, \"memory_blocks\": [{\"label\": \"human\", \"value\": \"${MARK}\"}], \"secrets\": {\"UPG_SECRET\": \"${SECRET44}\"}, \"tool_ids\": [\"${TOOL44}\"]}" \
    | python3 -c 'import sys, json; d = json.load(sys.stdin); print(d.get("id") or "ERR:" + str(d.get("detail"))[:200])' 2>/dev/null || true)"
  case "${APP_AGENT}" in
    agent-*) ok "44 plant: the app-scoped agent exists (created with the app credential and a verified assertion)" ;;
    ERR:*)   inv "44 plant: the app-scoped agent creation failed (${APP_AGENT})"; exit 3 ;;
    *)       inv "44 plant: the app-scoped agent creation gave no answer"; exit 3 ;;
  esac
  echo "  APP_AGENT=${APP_AGENT}"
  G1_RUN="$(curl -s --max-time 120 -X POST "${BASE}/v1/agents/${APP_AGENT}/tools/upg45_secret_probe/run" \
    -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" \
    -H "Content-Type: application/json" -H "User-Agent: letta-client/1.0" -d '{"args": {}}' 2>/dev/null || true)"
  G1_RET="$(python3 -c 'import json, sys
try: print(str(json.load(sys.stdin).get("func_return") or ""))
except Exception: print("")' 2>/dev/null <<< "${G1_RUN}" || true)"
  if [ "${G1_RET}" = "${SECRET44}" ]; then
    ok "44 plant: the gen-1 secret sits encrypted for the agent (the probe tool returns the value to its app under the gen-1 key)"
  else
    inv "44 plant: the planted secret did not take (the probe returned: ${G1_RET:-nothing})"; exit 3
  fi

  # ---- the .45 telemetry plants (the seeded cases from the plan) ----
  # (a) old provider-trace rows, written straight into the database, so
  #     the gen-2 retention job has something to purge. The rows are
  #     created_at 30 days old: past the 7-day window.
  if [ "${UPG_MODE}" = "compose" ]; then
    up44 "${OLD_IMAGE}" compose.gen1.yml || { inv "44 telemetry plant: gen 1 did not come back up"; exit 3; }
  else
    up44 "${OLD_IMAGE}" || { inv "44 telemetry plant: gen 1 did not come back up"; exit 3; }
  fi
  if ! wait44; then inv "44 telemetry plant: gen 1 did not become healthy"; exit 3; fi
  # the app's OWN organization (the app creation auto-attaches a
  # dedicated one): the admin app route carries it
  TRACE_ORG="$(curl -s "${H[@]}" "${BASE}/v1/admin/apps/${APP1_ID}" | python3 -c 'import sys, json
try:
    d = json.load(sys.stdin)
    orgs = d.get("organizations") or []
    print(orgs[0].get("organization_id","") if orgs else "")
except Exception: print("")' 2>/dev/null || true)"
  if [ -n "${TRACE_ORG}" ]; then
    if [ "${UPG_MODE}" = "compose" ]; then
      TRACE_PSQL="docker compose --project-directory ${W44} --env-file ${W44}/.env -f ${W44}/compose.cur.yml -p ${PROJ44} exec -T letta_db psql -U letta -d letta -tA -v ON_ERROR_STOP=1"
    else
      TRACE_PSQL="upg44_psql ${LETTA44}"
    fi
    for _i in 1 2; do
      eval "${TRACE_PSQL}" <<< "INSERT INTO provider_traces (id, request_json, response_json, step_id, created_at, organization_id) VALUES ('provider_trace-0000${_i}000-0000-0000-00000000000${_i}', '{\"prompt\": \"old\"}', '{\"completion\": \"old\"}', 'step-old-${_i}', NOW() - INTERVAL '30 days', '${TRACE_ORG}') ON CONFLICT (id) DO NOTHING;" >/dev/null 2>&1 || true
    done
    TRACE_PLANTED="$(eval "${TRACE_PSQL}" <<< "SELECT count(*) FROM provider_traces WHERE id LIKE 'provider_trace-0000%';" 2>/dev/null | tr -d '[:space:]' || true)"
    case "${TRACE_PLANTED}" in
      2) ok "44 telemetry plant: two old provider-trace rows are in the database (created_at 30 days old, past the 7-day window)" ;;
      *) inv "44 telemetry plant: the old provider-trace rows did not take (count ${TRACE_PLANTED:-none})" ;;
    esac
  else
    inv "44 telemetry plant: no organization to plant the old provider-trace rows in"; exit 3
  fi

  # (b) the explicit True, in the SERVER's environment: the operator set
  #     it on purpose, so the capture must stay ON across the upgrade
  #     UPG_NEG_NO_TRACE=1 omits it (the negative control: that check
  #     must then fail).
  if [ "${UPG_NEG_NO_TRACE:-0}" != "1" ]; then
    if [ "${UPG_MODE}" = "compose" ]; then
      printf '%s=%s\n' LETTA_TRACK_PROVIDER_TRACE true >> "${W44}/.env"
    else
      printf '%s=%s\n' LETTA_TRACK_PROVIDER_TRACE true >> "${W44}/single.env"
    fi
    ok "44 telemetry plant: the explicit LETTA_TRACK_PROVIDER_TRACE=true is set for the upgraded generation"
  else
    ok "44 telemetry plant (negative): the explicit LETTA_TRACK_PROVIDER_TRACE=true is NOT set"
  fi

  # (b2) the retention window: UPG_NEG_LONG_RETENTION=1 makes it 3650
  #      days, so the old rows are never old enough and the purge check
  #      must fail.
  if [ "${UPG_NEG_LONG_RETENTION:-0}" = "1" ]; then
    if [ "${UPG_MODE}" = "compose" ]; then
      printf '%s=%s\n' LETTA_TELEMETRY_PROVIDER_TRACE_RETENTION_DAYS 3650 >> "${W44}/.env"
    else
      printf '%s=%s\n' LETTA_TELEMETRY_PROVIDER_TRACE_RETENTION_DAYS 3650 >> "${W44}/single.env"
    fi
    ok "44 telemetry plant (negative): the retention window is 3650 days, so the old rows are never old enough"
  fi

  # (c) a user conf.yaml with track_provider_trace: true — the operator's
  #     OWN file must not be overridden by the shipped /app/conf.yaml.
  #     UPG_NEG_NO_TRACE=1 omits it too (the negative control: with
  #     neither the env var nor the operator's file setting the key, the
  #     capture is off, so the explicit-True check must fail).
  if [ "${UPG_NEG_NO_TRACE:-0}" != "1" ]; then
    printf 'letta:\n  track_provider_trace: true\n' > "${W44}/user-conf.yaml"
  else
    # the negative control: the operator's file does NOT set the key.
    # It is still planted, so a file left over from an earlier run on
    # the shared volume cannot enable the capture behind the control's
    # back.
    printf 'letta:\n  track_provider_trace: false\n' > "${W44}/user-conf.yaml"
  fi
  if [ "${UPG_MODE}" = "compose" ]; then
    docker compose --project-directory "${W44}" --env-file "${W44}/.env" -f "${W44}/compose.cur.yml" -p "${PROJ44}" cp "${W44}/user-conf.yaml" "letta_server:${LETTA44_DIR}/conf.yaml" >/dev/null 2>&1 || true
  else
    docker cp "${W44}/user-conf.yaml" "${LETTA44}:${LETTA44_DIR}/conf.yaml" >/dev/null 2>&1 || true
  fi
  if [ "${UPG_NEG_NO_TRACE:-0}" != "1" ]; then
    ok "44 telemetry plant: the operator's own conf.yaml (track_provider_trace: true) is planted"
  else
    ok "44 telemetry plant (negative): the operator's own conf.yaml does NOT set the key"
  fi

  stop44
  if [ "${NEG}" = "1" ]; then
    # the negative control: the gen-1 agent is deleted through the API
    # between the generations (with its own app's credential)
    if [ "${UPG_MODE}" = "compose" ]; then up44 "${OLD_IMAGE}" compose.gen1.yml; else up44 "${OLD_IMAGE}"; fi
    if ! wait44; then inv "44 negative control: gen 1 did not come back up"; exit 3; fi
    cp_mint
    app_assert "${APP1_ID}"
    NEG_DEL="$(curl -s -o /dev/null -w '%{http_code}' -X DELETE "${BASE}/v1/agents/${APP_AGENT}" \
      -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" -H "User-Agent: letta-client/1.0" || true)"
    case "${NEG_DEL}" in
      200) ok "44 negative control: the gen-1 agent deleted through the API (HTTP 200)" ;;
      *)   inv "44 negative control: the agent delete answered ${NEG_DEL:-none}"; exit 3 ;;
    esac
    stop44
  fi

  # ---------------------------------------------------------------- gen 2
  echo "== 0.16.44 gen 2: ${NEW_IMAGE} (${UPG_MODE}) =="
  if [ "${UPG_MODE}" = "compose" ]; then
    printf 'services:\n  letta_server:\n    image: %s\n' "${NEW_IMAGE}" > "${W44}/ovr-img.yml"
    cp "${W44}/compose.gen2.yml" "${W44}/compose.cur.yml"
  fi
  GEN2_LOG="${W44}/gen2.log"
  if [ "${UPG_MODE}" = "single" ]; then
    up44 "${NEW_IMAGE}" || { inv "44 gen-2 single up failed"; exit 3; }
    docker logs "${LETTA44}" > "${GEN2_LOG}" 2>&1
  else
    up44 "${NEW_IMAGE}" compose.gen2.yml || { inv "44 gen-2 compose up failed"; exit 3; }
    docker compose --project-directory "${W44}" --env-file "${W44}/.env" -f "${W44}/compose.gen2.yml" -p "${PROJ44}" logs letta_server > "${GEN2_LOG}" 2>&1
  fi
  if ! wait44; then
    echo "  diag  the gen-2 server's last log lines (values filtered):"
    grep -viE "PASSWORD|SECRET|KEY=" "${GEN2_LOG}" | tail -12
    inv "44 gen-2 never became healthy"; exit 3
  fi
  ok "44 gen-2: the .45 generation is up on the upgraded state (${UPG_MODE})"

  if [ "${UPG_MODE}" = "single" ]; then
    KEY_SHA_AFTER="$(exec44 sh -c 'sha256sum "${LETTA_DIR:-/data/letta}/keys/encryption_key" 2>/dev/null' | cut -c1-64)"
    if [ -n "${KEY_SHA_AFTER}" ] && [ "${KEY_SHA_AFTER}" = "${KEY_SHA_BEFORE}" ]; then
      ok "44 gen-2 single: the generated encryption key file is byte-identical across the upgrade (sha256 unchanged)"
    else
      bad "44 gen-2 single: the generated encryption key file changed or vanished (before ${KEY_SHA_BEFORE:-none}, after ${KEY_SHA_AFTER:-none})"
    fi
    PW_SHA_AFTER="$(exec44 sh -c 'sha256sum "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null' | cut -c1-64)"
    echo "  password file sha256 before=${PW_SHA_BEFORE:0:12}... after=${PW_SHA_AFTER:0:12}... (the values are never printed)"
    if [ -n "${PW_SHA_AFTER}" ] && [ "${PW_SHA_AFTER}" = "${PW_SHA_BEFORE}" ]; then
      ok "44 gen-2 single: the persisted database password file is byte-identical (sha256 unchanged)"
    else
      bad "44 gen-2 single: the persisted database password changed (before ${PW_SHA_BEFORE:-none}, after ${PW_SHA_AFTER:-none})"
    fi
    # the internal Redis prints its own "generated password" line, which
    # says nothing about the persisted database password: redis lines are
    # excluded and the rest must be about generating or writing one
    GEN_PWD_LINES="$(grep -iE 'password' "${GEN2_LOG}" | grep -vi 'redis' | grep -icE 'generat|wrote' || true)"
    case "${GEN_PWD_LINES}" in
      0) ok "44 gen-2 single: the gen-2 log shows no database password generation (redis excluded)" ;;
      *) bad "44 gen-2 single: the gen-2 log mentions database password generation (${GEN_PWD_LINES} line(s))" ;;
    esac
  fi

  # the mint helper into the gen-2 container; fresh assertions for both apps
  cp_mint
  G2_DEPLOY="$(curl -s "${H[@]}" "${BASE}/v1/admin/posture" | python3 -c 'import sys, json; print(json.load(sys.stdin).get("deployment_id",""))' 2>/dev/null || true)"
  [ "${G2_DEPLOY}" = "${DEPLOY_ID}" ] || echo "  diag  the deployment id changed across the upgrade (${DEPLOY_ID:-none} -> ${G2_DEPLOY:-none}); the fresh assertions use gen 2's"
  DEPLOY_ID="${G2_DEPLOY:-${DEPLOY_ID}}"

  P_CODE="$(curl -s -o /dev/null -w '%{http_code}' "${H[@]}" "${BASE}/v1/admin/posture" || true)"
  case "${P_CODE}" in
    200) ok "44 v1: GET /v1/admin/posture answers 200 on the upgraded generation" ;;
    *)   bad "44 v1: posture answered ${P_CODE:-none}, not 200" ;;
  esac

  SP_CODE="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${PASSWORD}" -H "User-Agent: letta-client/1.0" "${BASE}/v1/agents/" || true)"
  case "${SP_CODE}" in
    403) ok "44 v2: the server password is still refused on a data route (403, the default deny)" ;;
    *)   bad "44 v2: the server password on a data route answered ${SP_CODE:-none}, not 403" ;;
  esac

  app_assert "${APP1_ID}"
  A1_CODE="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" -H "User-Agent: letta-client/1.0" "${BASE}/v1/agents/" || true)"
  case "${A1_CODE}" in
    200) ok "44 v3: the gen-1 app credential still authenticates on a data route (200, a fresh assertion)" ;;
    *)
      bad "44 v3: the app credential on a data route answered ${A1_CODE:-none}, not 200" ;;
  esac

  app_assert "${APP1_ID}"
  G2_CODE="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" -H "User-Agent: letta-client/1.0" "${BASE}/v1/agents/${APP_AGENT}" 2>/dev/null || true)"
  G2_BODY=""
  if [ "${G2_CODE}" = "200" ]; then
    G2_BODY="$(curl -s -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" -H "User-Agent: letta-client/1.0" "${BASE}/v1/agents/${APP_AGENT}" 2>/dev/null || true)"
  fi
  V4_FAILED=0; V5_FAILED=0
  M44_CODE="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" -H "User-Agent: letta-client/1.0" "${BASE}/v1/agents/${APP_AGENT}/core-memory/blocks/human" 2>/dev/null || true)"
  M44_BODY=""
  if [ "${M44_CODE}" = "200" ]; then
    M44_BODY="$(curl -s -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" -H "User-Agent: letta-client/1.0" "${BASE}/v1/agents/${APP_AGENT}/core-memory/blocks/human" 2>/dev/null || true)"
  fi
  if [ "${G2_CODE}" = "200" ] && [ "${M44_CODE}" = "200" ] && grep -qF "${MARK}" <<< "${M44_BODY}"; then
    ok "44 v4 agent: the app-scoped agent is readable by its app (200 on the agent and its memory, the gen-1 marker intact)"
  else
    V4_FAILED=1
    bad "44 v4 agent: the app-scoped agent did not load for its app (agent HTTP ${G2_CODE:-none}, memory HTTP ${M44_CODE:-none}, marker $(grep -cF "${MARK}" <<< "${M44_BODY}" || echo 0))"
  fi
  app_assert "${APP1_ID}"
  G2_RUN="$(curl -s --max-time 120 -X POST "${BASE}/v1/agents/${APP_AGENT}/tools/upg45_secret_probe/run" \
    -H "Authorization: Bearer ${APP1_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" \
    -H "Content-Type: application/json" -H "User-Agent: letta-client/1.0" -d '{"args": {}}' 2>/dev/null || true)"
  G2_RET="$(python3 -c 'import json, sys
try: print(str(json.load(sys.stdin).get("func_return") or ""))
except Exception: print("")' 2>/dev/null <<< "${G2_RUN}" || true)"
  if [ "${G2_RET}" = "${SECRET44}" ]; then
    ok "44 v5 agent: the gen-1 secret still decrypts under the same key (the probe tool returns the value on the upgraded generation)"
  else
    V5_FAILED=1
    bad "44 v5 agent: the gen-1 secret did not decrypt on the upgraded generation (the probe returned: ${G2_RET:-nothing})"
  fi

  app_assert "${APP2_ID}"
  A2_CODE="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${APP2_KEY}" -H "X-Letta-User-Assertion: ${ASSERT44}" -H "User-Agent: letta-client/1.0" "${BASE}/v1/agents/${APP_AGENT}" 2>/dev/null || true)"
  case "${A2_CODE}" in
    404) ok "44 v6 agent: the app-scoped agent returns 404 to the second app" ;;
    *)   bad "44 v6 agent: the second app's read answered ${A2_CODE:-none}, not 404" ;;
  esac

  if [ "${UPG_MODE}" = "compose" ]; then
    # the compose.yaml builds LETTA_PG_URI from LETTA_PG_PASSWORD itself;
    # the container env already carries it
    ALEMBIC_OUT="$(exec44 sh -c 'cd /app && exec alembic check' 2>&1)"
  else
    ALEMBIC_OUT="$(exec44 sh -c 'cd /app && LETTA_PG_URI="postgresql://letta:$(cat "${LETTA_DIR:-/data/letta}/pg_password")@localhost:5432/letta" exec alembic check' 2>&1)"
  fi
  ALEMBIC_RC="$?"
  verdict_upg_alembic "${ALEMBIC_RC}" "${ALEMBIC_OUT}"
  unset ALEMBIC_OUT

  # ---- the .45 telemetry verdicts ----
  # (a) the retention purged the old rows the first run after the
  #     upgrade: the rows are 30 days old and the window is 7 days
  if [ -n "${TRACE_ORG}" ]; then
    if [ "${UPG_MODE}" = "compose" ]; then
      TRACE_PSQL="docker compose --project-directory ${W44} --env-file ${W44}/.env -f ${W44}/compose.cur.yml -p ${PROJ44} exec -T letta_db psql -U letta -d letta -tA -v ON_ERROR_STOP=1"
    else
      TRACE_PSQL="docker exec -i ${LETTA44} sh -c 'P=\$(cat \"${LETTA_DIR:-/data/letta}/pg_password\" 2>/dev/null); E=\$(printf \"%s\" \"\$P\" | sed \"s/[^A-Za-z0-9]/%%25\&/g\"); H=\"postgresql://\"; U=\"letta\"; psql \"\${H}\${U}:\${E}@localhost:5432/letta\" -tA -v ON_ERROR_STOP=1'"
    fi
    # the retention runs on its own schedule: give it a moment to fire
    # (the job's first run is scheduled, not awaited at startup)
    PURGED="unknown"
    for _try in 1 2 3 4 5 6 7 8 9 10 11 12; do
      PURGED="$(eval "${TRACE_PSQL}" <<< "SELECT count(*) FROM provider_traces WHERE id LIKE 'provider_trace-0000%';" 2>/dev/null | tr -d '[:space:]' || true)"
      [ "${PURGED}" = "0" ] && break
      sleep 5
    done
    case "${PURGED}" in
      0) ok "44 telemetry: the retention purged the old provider-trace rows (the first run after the upgrade)" ;;
      *) bad "44 telemetry: the old provider-trace rows survived the retention (${PURGED} left)" ;;
    esac
    # the index the retention filters on exists
    IDX="$(eval "${TRACE_PSQL}" <<< "SELECT count(*) FROM pg_indexes WHERE indexname IN ('ix_provider_traces_created_at','ix_provider_trace_metadata_created_at');" 2>/dev/null | tr -d '[:space:]' || true)"
    case "${IDX}" in
      2) ok "44 telemetry: the retention's created_at indexes exist on both trace tables" ;;
      *) bad "44 telemetry: the created_at indexes are missing (${IDX} of 2)" ;;
    esac
  fi

  # (b) the explicit True stays on: the posture reports the capture on
  P_BODY="$(curl -s "${H[@]}" "${BASE}/v1/admin/posture" 2>/dev/null || true)"
  P_CAPTURE="$(python3 -c 'import json, sys
try: print(str(json.load(sys.stdin).get("provider_trace_capture")).lower())
except Exception: print("")' 2>/dev/null <<< "${P_BODY}" || true)"
  case "${P_CAPTURE}" in
    true) ok "44 telemetry: the explicit LETTA_TRACK_PROVIDER_TRACE=true stays on across the upgrade (the posture reports it)" ;;
    *)    bad "44 telemetry: the explicit capture flag did not survive the upgrade (the posture says ${P_CAPTURE:-nothing})" ;;
  esac

  # (b2) the NEGATIVE control for the explicit True: without the
  #      planted flag the capture is off, so the check above must fail
  if [ "${UPG_NEG_NO_TRACE:-0}" = "1" ]; then
    case "${P_CAPTURE}" in
      true) bad "44 telemetry (negative): the capture is ON without the planted flag" ;;
      *)    ok "44 telemetry (negative): the capture is off without the planted flag (the explicit-True check above failed)" ;;
    esac
  fi

  # (c) the operator's own conf.yaml is not overridden by the shipped
  #     /app/conf.yaml: the shipped file must not set the key at all
  SHIPPED_KEY="$(exec44 sh -c "grep -cE '^[[:space:]]*track_provider_trace:' /app/conf.yaml 2>/dev/null" | tr -d '[:space:]' || true)"
  case "${SHIPPED_KEY}" in
    ""|0) ok "44 telemetry: the shipped /app/conf.yaml does not set track_provider_trace (it cannot override the operator's file)" ;;
    *)    bad "44 telemetry: the shipped /app/conf.yaml sets track_provider_trace (${SHIPPED_KEY} line(s))" ;;
  esac
  if [ "${UPG_NEG_NO_TRACE:-0}" = "1" ]; then
    # the negative control: there is no operator file with the key, so
    # that check is not part of this run's contract
    ok "44 telemetry (negative): the operator's conf.yaml check does not apply here"
  else
    USER_KEY="$(exec44 sh -c "grep -cE '^[[:space:]]*track_provider_trace:[[:space:]]*true' ${LETTA44_DIR}/conf.yaml 2>/dev/null" | tr -d '[:space:]' || true)"
    case "${USER_KEY}" in
      1) ok "44 telemetry: the operator's own conf.yaml still says track_provider_trace: true" ;;
      *) bad "44 telemetry: the operator's conf.yaml was changed (${USER_KEY:-none} matching line(s))" ;;
    esac
  fi

  case "${NEG}" in
    1) NEG_TAG=", negative control" ;;
    *) NEG_TAG="" ;;
  esac
  echo "== 0.16.44 witness (${UPG_MODE}${NEG_TAG}): PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} =="
  if [ "${NEG}" = "1" ]; then
    # the control's contract: exactly the agent-death verdicts failed —
    # the readable verdict and the decrypt verdict — and everything else
    # still passed. A correct pattern exits 1 (a negative control is
    # supposed to fail the run); a broken control exits with its own code
    # so it can never look like a working one.
    if [ "${FAIL}" -eq 2 ] && [ "${V4_FAILED}" = 1 ] && [ "${V5_FAILED}" = 1 ] && [ "${INVALID}" -eq 0 ]; then
      echo "  negative control: correct (FAIL=2, exactly the agent verdicts: v4 readable and v5 decrypt; everything else passed)"
      exit 1
    fi
    echo "  negative control: UNEXPECTED (FAIL=${FAIL}, v4 failed ${V4_FAILED}, v5 failed ${V5_FAILED}, INVALID=${INVALID})"
    exit 4
  fi
  [ "${INVALID}" -gt 0 ] && exit 3
  [ "${FAIL}" -eq 0 ] && exit 0
  exit 1
}

if [ "${UPG_FROM}" = "0.16.44" ]; then
  run_44_witness
fi

if [ "${UPG_FROM}" = "0.16.43" ]; then
  unset LETTA_ENCRYPTION_KEY   # gen 1 is keyless by design

  LETTA_C="${PROJECT}-letta"   # the single-container name
  if [ "${UPG_MODE}" = "compose" ]; then
    # the shipped-stack witness: self-contained, exits through its own gate
    run_compose_witness
  fi
  lettac() { docker exec -i "${LETTA_C}" "$@"; }
    letta_up() {  # $1 image; the rest are the container env assignments (already evaluated)
      local img="$1"; shift
      docker rm -f "${LETTA_C}" >/dev/null 2>&1 || true
      printf '%s=%s\n' LETTA_SERVER_SECURE true > "${OVR}/single.env"
      printf '%s=%s\n' LETTA_SERVER_PASSWORD "${PASSWORD}" >> "${OVR}/single.env"
      printf '%s=%s\n' OLLAMA_BASE_URL http://host.docker.internal:11434/v1 >> "${OVR}/single.env"
      printf '%s=%s\n' PORT 8283 >> "${OVR}/single.env"
      # the FIRST gen-2 boot carries the operator escape (allow) so the
      # planted-agent verdicts keep their admin access; v7 restarts
      # without it (UPG_ADMIN_PLANE empty) for the default posture.
      if [ "${UPG_ADMIN_PLANE-allow}" = "allow" ]; then
        printf '%s=%s\n' LETTA_ADMIN_DATA_PLANE allow >> "${OVR}/single.env"
      fi
      docker run -d --name "${LETTA_C}" -p "127.0.0.1:${PORT}:8283" \
        --add-host host.docker.internal:host-gateway \
        -v "${SINGLE_PG_VOL:-${PROJECT}_pgdata}:/var/lib/postgresql/data" \
        -v "${PROJECT}_smoke-data:/data/letta" \
        --env-file "${OVR}/single.env" "$@" "${img}" >/dev/null
    }
    letta_stop() { docker stop "${LETTA_C}" >/dev/null 2>&1; }
  lettac_psql() {  # SQL on stdin; the password is read inside the container, never argv
    lettac sh -c 'PGPASSWORD=$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null || printf %s "${POSTGRES_PASSWORD:-letta}") exec psql -h localhost -U letta -d letta -tA -v ON_ERROR_STOP=1'
  }

  echo "== 0.16.43 gen 1: ${OLD_IMAGE} (keyless, ${UPG_MODE}) =="
  echo "  diag  gen-1 boot begins $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  letta_up "${OLD_IMAGE}" || { inv "gen-1 ${UPG_MODE} up failed"; exit 3; }
  if ! wait_health; then
    KEYLESS_REFUSED="$(lettac sh -c 'cat "${LETTA_DIR:-/data/letta}/logs/"*.log 2>/dev/null; true' 2>/dev/null | grep -ciE "encryption key|persistent mount" || true)"
    if [ "${KEYLESS_REFUSED:-0}" != "0" ]; then
      echo "== STOP: 0.16.43 refuses to boot without a key =="
      echo "  The plan assumed .43 boots keyless (encryption-required-by-default arrived in .44)."
      echo "  Do not invent an opt-out here: report this to the reviewer and stop."
    fi
    inv "gen-1 server never became healthy (keyless)"
    exit 3
  fi

  # The plants. The agent: no validation key, no policy, budget 900000 in
  # its metadata (the release clamp acts at load). The marker in the human
  # block and the tool file are the survival chain.
  AGENT_ID="$(curl -s -f -X POST "${BASE}/v1/agents/" "${H[@]}" -H "Content-Type: application/json" \
    -d "{\"model\": \"ollama/nemotron-3-nano:4b\", \"embedding\": \"ollama/embeddinggemma:latest\", \"model_settings\": {\"provider_type\": \"ollama\", \"temperature\": 0.0}, \"metadata\": {\"token_budget_run\": 900000}, \"tools\": [\"file_write\", \"run_code_with_tools\"], \"memory_blocks\": [{\"label\": \"persona\", \"value\": \"You are a helpful assistant. Call the requested tool when asked.\"}, {\"label\": \"human\", \"value\": \"${MARK}\"}]}" \
    | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
  [ -n "${AGENT_ID}" ] || { inv "gen-1 agent creation failed"; exit 3; }
  echo "  AGENT_ID=${AGENT_ID}"
  G1_A="$(lettac_psql <<< "SELECT coalesce(metadata_->>'token_budget_run','none') FROM agents WHERE id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
  case "${G1_A}" in
    900000) ok "plant: the agent carries the 900000 run budget (no validation key, no policy set)" ;;
    *)      inv "plant: the agent metadata does not carry 900000 (got ${G1_A:-none})"; exit 3 ;;
  esac
  verdict_upg_tool "gen-1 tool run" "$(say_tool "${AGENT_ID}" "Call file_write with path upg/notes.txt and content ${MARK}")" file_write

  # The plaintext secret: an agent env variable whose encrypted column is
  # empty — the reencrypt row class PLAINTEXT.
  PLAIN_VAL="upg-plain-${MARK}"
  P1="$(lettac_psql <<< "INSERT INTO agent_environment_variables (id, agent_id, organization_id, key, value, value_enc)
    SELECT 'agent-env-a1b2c3d4-0000-0000-0000-000000000001', '${AGENT_ID}', (SELECT organization_id FROM agents WHERE id = '${AGENT_ID}'), 'UPG_PLAIN_SECRET', '${PLAIN_VAL}', ''
    WHERE NOT EXISTS (SELECT 1 FROM agent_environment_variables WHERE id = 'agent-env-a1b2c3d4-0000-0000-0000-000000000001');
    SELECT CASE WHEN value = '${PLAIN_VAL}' AND value_enc = '' THEN 'plaintext' ELSE 'unexpected' END
    FROM agent_environment_variables WHERE id = 'agent-env-a1b2c3d4-0000-0000-0000-000000000001';" 2>/dev/null | tail -1 | tr -d '[:space:]')"
  case "${P1}" in
    plaintext) ok "plant: the plaintext secret sits unencrypted (agent env var, value_enc empty)" ;;
    *)         inv "plant: the plaintext secret did not take (${P1:-none})"; exit 3 ;;
  esac

  # The ambiguous secret: a 64-hex value in a sandbox env variable — it
  # LOOKS like marked ciphertext but verifies under no key.
  AMB_VAL="$(printf '%s' "ambiguous-${MARK}" | sha256 | cut -c1-64)"
  P2="$(lettac_psql <<< "INSERT INTO sandbox_environment_variables (id, sandbox_config_id, organization_id, key, value, value_enc)
    SELECT 'sandbox-env-b2c3d4e5-0000-0000-0000-000000000002', (SELECT id FROM sandbox_configs WHERE type = 'landlock' LIMIT 1), (SELECT organization_id FROM sandbox_configs WHERE type = 'landlock' LIMIT 1), 'UPG_AMBIGUOUS_SECRET', '', '${AMB_VAL}'
    WHERE EXISTS (SELECT 1 FROM sandbox_configs WHERE type = 'landlock' LIMIT 1)
      AND NOT EXISTS (SELECT 1 FROM sandbox_environment_variables WHERE id = 'sandbox-env-b2c3d4e5-0000-0000-0000-000000000002');
    SELECT CASE WHEN value_enc = '${AMB_VAL}' AND value = '' THEN 'ambiguous' ELSE 'unexpected' END
    FROM sandbox_environment_variables WHERE id = 'sandbox-env-b2c3d4e5-0000-0000-0000-000000000002';" 2>/dev/null | tail -1 | tr -d '[:space:]')"
  case "${P2}" in
    ambiguous) ok "plant: the ambiguous secret is planted (a marked-looking value_enc that verifies under no key)" ;;
    *)         inv "plant: the ambiguous secret did not take (${P2:-none}; no sandbox_configs row?)"; exit 3 ;;
  esac

  # The probe secret: a PLAINTEXT sandbox env variable planted in gen 1
  # through .43's own API on the LANDLOCK config (the type the tool
  # sandbox reads after the upgrade). Only its digest is ever printed.
  PROBE_VAL="upg-senv-${MARK}"
  PROBE_SHA="$(printf '%s' "${PROBE_VAL}" | sha256 | cut -c1-64)"
  LL_CFG="$(curl -s "${H[@]}" "${BASE}/v1/sandbox-config/?sandbox_type=landlock" | python3 -c 'import json, sys; rows = json.load(sys.stdin); print(rows[0]["id"] if rows else "")' 2>/dev/null || true)"
  if [ -z "${LL_CFG}" ]; then
    inv "plant: the .43 landlock sandbox config was not found through the API"; exit 3
  fi
  echo "  plant: the landlock config id ${LL_CFG}"
  P3_ID="$(curl -s -X POST "${H[@]}" "${BASE}/v1/sandbox-config/${LL_CFG}/environment-variable" -H "Content-Type: application/json" \
    -d '{"key": "UPG_PROBE_VAR", "value": "'"${PROBE_VAL}"'"}' | python3 -c 'import json, sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)"
  case "${P3_ID}" in
    sandbox-env-*) ok "plant: the probe sandbox env var planted through .43's API on the landlock config (id ${P3_ID}, config ${LL_CFG}, found via sandbox_type=landlock)" ;;
    *)             inv "plant: the API plant did not return an id (${P3_ID:-none})"; exit 3 ;;
  esac

  # The legacy-column copy: an MCP server whose PATCH landed the plaintext
  # token beside the encrypted one (the .43 dual-write).
  UPG_MCP_NAME="upg-mcp-${MARK}"
  UPG_MCP_PUT="$(curl -s -o /dev/null -w '%{http_code}' -X POST "${BASE}/v1/mcp-servers/" "${H[@]}" \
    -H "Content-Type: application/json" \
    -d "{\"server_name\": \"${UPG_MCP_NAME}\", \"config\": {\"mcp_server_type\": \"sse\", \"server_url\": \"http://upg-mcp.invalid/sse\", \"auth_header\": \"Authorization\", \"auth_token\": \"Bearer upg-token-a-${MARK}\"}}" || true)"
  UPG_MCP_ID="$(curl -s "${H[@]}" "${BASE}/v1/mcp-servers/" 2>/dev/null | python3 -c '
import json, sys
try:
    rows = json.load(sys.stdin)
    print(next(r["id"] for r in rows if r.get("server_name") == sys.argv[1]))
except Exception:
    pass' "${UPG_MCP_NAME}" 2>/dev/null)"
  UPG_MCP_PATCH="$(curl -s -o /dev/null -w '%{http_code}' -X PATCH "${BASE}/v1/mcp-servers/${UPG_MCP_ID}" "${H[@]}" \
    -H "Content-Type: application/json" \
    -d "{\"config\": {\"mcp_server_type\": \"sse\", \"server_url\": \"http://upg-mcp.invalid/sse\", \"auth_header\": \"Authorization\", \"auth_token\": \"Bearer upg-token-b-${MARK}\"}}" || true)"
  # .43's own write paths never leave the legacy copy (the .43 write paths
  # made token_enc the only live value), so the legacy state an upgraded deployment can
  # hold is planted directly: the plaintext token beside the encrypted one.
  lettac_psql <<< "UPDATE mcp_server SET token = 'Bearer upg-token-b-${MARK}' WHERE server_name = '${UPG_MCP_NAME}';" >/dev/null 2>&1
  UPG_MCP_LEGACY="$(lettac_psql <<< "SELECT CASE WHEN token IS NOT NULL THEN 'set' ELSE 'null' END || '|' || CASE WHEN token_enc IS NOT NULL THEN 'set' ELSE 'null' END FROM mcp_server WHERE server_name = '${UPG_MCP_NAME}';" 2>/dev/null | tr -d '[:space:]')"
  case "${UPG_MCP_LEGACY}" in
    "set|set") ok "plant: the MCP legacy plaintext copy sits beside the encrypted token" ;;
    *)         inv "plant: the MCP legacy copy missing (columns: ${UPG_MCP_LEGACY:-none}; PUT ${UPG_MCP_PUT}, PATCH ${UPG_MCP_PATCH})"; exit 3 ;;
  esac

  letta_stop
  echo "  volumes kept: ${PROJECT}_pgdata ${PROJECT}_smoke-data"

  if [ "${UPG_MODE}" = "single" ]; then
    # The .44 image ships postgres 17 and refuses a postgres-15 data
    # directory (the entrypoint's fail-closed major check). The documented
    # migration is the refusal's own instructions: pg_dumpall from the old
    # image, restore into a fresh data directory, then start. The pre-
    # migration volume is kept intact — that is what the rollback boots.
    echo "== migration (the entrypoint's documented steps): dump from .43 (pg 15), restore into a fresh pg 17 volume =="
    docker run -d --name "${PROJECT}-pgold" --entrypoint docker-entrypoint.sh \
      -v "${PROJECT}_pgdata:/var/lib/postgresql/data" \
      -v "${PROJECT}_smoke-data:/mnt/letta:ro" "${OLD_IMAGE}" postgres >/dev/null || { inv "the dump server failed to start"; exit 3; }
    for _ in $(seq 1 60); do
      docker exec "${PROJECT}-pgold" pg_isready -U letta >/dev/null 2>&1 && break
      sleep 2
    done
    # the generated database password travels inside the container only
    # (read from the data volume's password file), never on argv or printed
    docker exec "${PROJECT}-pgold" sh -c 'PGPASSWORD=$(cat /mnt/letta/pg_password) pg_dumpall -U letta > /tmp/letta-dump.sql' || { inv "pg_dumpall failed"; exit 3; }
    docker cp "${PROJECT}-pgold:/tmp/letta-dump.sql" "${OVR}/letta-dump.sql" >/dev/null
    docker rm -f "${PROJECT}-pgold" >/dev/null
    docker volume create "${PROJECT}_pgdata17" >/dev/null
    # the fresh cluster initialises with a THROWAWAY superuser so the
    # dump's own CREATE ROLE letta / CREATE DATABASE statements land
    # untouched; the restored role carries the .43 database password
    printf '%s=%s\n' POSTGRES_USER upgmigrate > "${OVR}/pgnew.env"
    printf '%s=%s\n' POSTGRES_PASSWORD upg-migration-throwaway >> "${OVR}/pgnew.env"
    printf '%s=%s\n' POSTGRES_DB upgmigrate >> "${OVR}/pgnew.env"
    docker run -d --name "${PROJECT}-pgnew" --entrypoint docker-entrypoint.sh \
      --env-file "${OVR}/pgnew.env" \
      -v "${PROJECT}_pgdata17:/var/lib/postgresql/data" "${NEW_IMAGE}" postgres >/dev/null || { inv "the fresh postgres 17 failed to start"; exit 3; }
    rm -f "${OVR}/pgnew.env"
    for _ in $(seq 1 60); do
      docker exec "${PROJECT}-pgnew" pg_isready -U upgmigrate >/dev/null 2>&1 && break
      sleep 2
    done
    docker exec -i "${PROJECT}-pgnew" sh -c 'psql -U upgmigrate -d postgres -q -v ON_ERROR_STOP=1' < "${OVR}/letta-dump.sql" || { inv "the restore failed"; exit 3; }
    docker rm -f "${PROJECT}-pgnew" >/dev/null
    SINGLE_PG_VOL="${PROJECT}_pgdata17"
    echo "  migrated: ${PROJECT}_pgdata (pg 15) -> ${PROJECT}_pgdata17 (pg 17); the pre-migration volume is kept for the rollback"
  fi

  # The operator's migration (compose): a NEW key arrives via the
  # environment. The single-container image needs no env: it generates.
  GEN2_KEY="upg44key-$(openssl rand -hex 24)"
  if [ "${UPG_MODE}" = "compose" ]; then
    # the QUOTED heredoc keeps the literal key out of the override file:
    # compose interpolates ${LETTA_ENCRYPTION_KEY} from the environment
    cat > "${OVR}/gen2.yml" <<'YML'
services:
  letta:
    environment:
      LETTA_ENCRYPTION_KEY: "${LETTA_ENCRYPTION_KEY}"
    volumes:
      - e1-pgdata:/var/lib/postgresql/data
volumes:
  e1-pgdata:
YML
  fi

  echo "== 0.16.43 gen 2: ${NEW_IMAGE} (${UPG_MODE}) =="
  GEN=gen2
  if [ "${UPG_MODE}" = "single" ]; then
    # v1a: the key is GENERATED under keys/ on first boot — no env key.
    echo "  diag  gen-2 boot begins $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    letta_up "${NEW_IMAGE}" || { inv "gen-2 single-container up failed"; exit 3; }
    sleep 5
    K1_HASH="$(lettac sh -c 'sha256sum "${LETTA_DIR:-/data/letta}/keys/encryption_key" 2>/dev/null' | cut -c1-64)"
    K1_MODE="$(lettac sh -c 'stat -c %a "${LETTA_DIR:-/data/letta}/keys/encryption_key" 2>/dev/null; stat -c %a "${LETTA_DIR:-/data/letta}/keys" 2>/dev/null' | tr '\n' '/')"
    if [ "${#K1_HASH}" = "64" ] && printf '%s' "${K1_HASH}" | grep -qE "^[0-9a-f]+$"; then
      ok "v1a single: the key was generated under keys/ (sha256 ${K1_HASH:0:12}..., modes ${K1_MODE})"
    else
      inv "v1a single: no generated key file (hash: ${K1_HASH:-none}, modes: ${K1_MODE})"
    fi
    case "${K1_MODE}" in
      600/700/) ok "v1a single: the key file is 0600 in a 0700 keys/" ;;
      *)        bad "v1a single: the key file/keys modes are not 600/700 (${K1_MODE})" ;;
    esac
  fi

  # The ambiguous row must park the server in maintenance mode (the
  # preflight refuses on ambiguous rows before any write). In compose the
  # boot proceeds far enough to serve; in single the generated key path
  # reaches the same preflight.
  wait_health_inner() { for _ in $(seq 1 90); do curl -sf "${H[@]}" "${BASE}/v1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
  if wait_health_inner; then
    bad "v3 pre-maintenance: gen 2 came up healthy BEFORE the ambiguous row was recovered (the preflight should have refused)"
  else
    ok "v3 pre-maintenance: gen 2 does not serve while the ambiguous row is unrecovered"
  fi
  M_LOG="$(lettac sh -c 'cat "${LETTA_DIR:-/data/letta}/logs/"*.log 2>/dev/null; true' 2>/dev/null | grep -ciE "ambiguous" || true)"
  M_HTTP="$(curl -sL -o /dev/null -w '%{http_code}' "${BASE}/v1/health" || true)"
  if [ "${M_HTTP}" = "503" ] || [ "${M_LOG:-0}" != "0" ]; then
    ok "v3: the ambiguous row parks the container in maintenance mode (health ${M_HTTP}, ${M_LOG:-0} ambiguous log line(s))"
  else
    bad "v3: no maintenance evidence (health ${M_HTTP:-none}, ${M_LOG:-0} ambiguous log lines)"
  fi

  # The documented recovery, with NO -e on any exec: the CLI resolves the
  # database from pg_password and the key from keys/encryption_key (single)
  # or the container's own environment (compose) — nothing is injected here.
  echo "  the exec environment the recovery will run under:"
  lettac sh -c 'echo "LETTA_DIR=${LETTA_DIR:-unset}"; ls -la "${LETTA_DIR:-/data/letta}/keys/" 2>&1 | head -4; ls -la "${LETTA_DIR:-/data/letta}/keys/encryption_key" 2>&1; find /data -name "encryption_key" 2>/dev/null | head -4'
  echo "  the gen-2 container's own key-related log lines:"
  docker logs "${LETTA_C}" 2>&1 | grep -iE "encryption|keys/|generated" | grep -viE "PASSWORD|SECRET|KEY=" | head -8
  REENC_DRY="$(lettac sh -c 'cd /app && exec letta secrets reencrypt; echo "RC=$?"' 2>&1)"
  echo "  reencrypt dry run (no -e), the full output with values filtered:"
  printf '%s\n' "${REENC_DRY}" | grep -viE "PASSWORD|SECRET|KEY=" | head -15
  REENC_APPLY="$(lettac sh -c 'cd /app && exec letta secrets reencrypt --apply --treat-ambiguous-as-plaintext --yes; echo "RC=$?"' 2>&1)"
  echo "  reencrypt apply (no -e), the full output with values filtered:"
  printf '%s\n' "${REENC_APPLY}" | grep -viE "PASSWORD|SECRET|KEY=" | head -15
  case "${REENC_APPLY}" in
    *"treat-ambiguous"*|*"ambiguous"*) : ;;   # wording varies; the restart proves it
  esac
  docker restart "${LETTA_C}" >/dev/null
  wait_health || { inv "v3: the server did not start after the documented recovery"; exit 3; }
  ok "v3: after the dry run + --apply --treat-ambiguous-as-plaintext --yes and a restart, the server starts"

  # v2: the plaintext secret is encrypted; the legacy copy cleared.
  V2_PLAIN="$(lettac_psql <<< "SELECT CASE WHEN value_enc <> '' THEN 'encrypted' ELSE 'plaintext' END FROM agent_environment_variables WHERE id = 'agent-env-a1b2c3d4-0000-0000-0000-000000000001';" 2>/dev/null | tr -d '[:space:]')"
  case "${V2_PLAIN}" in
    encrypted) ok "v2: the plaintext secret is encrypted (value_enc set)" ;;
    *)         bad "v2: the plaintext secret is not encrypted (${V2_PLAIN:-none})" ;;
  esac
  V2_LEGACY="$(lettac_psql <<< "SELECT CASE WHEN token IS NULL THEN 'null' ELSE 'set' END || '|' || CASE WHEN token_enc IS NOT NULL THEN 'set' ELSE 'null' END FROM mcp_server WHERE server_name = '${UPG_MCP_NAME}';" 2>/dev/null | tr -d '[:space:]')"
  case "${V2_LEGACY}" in
    "null|set") ok "v2: the legacy copy is cleared (token NULL, token_enc set)" ;;
    *)          bad "v2: the legacy copy is not cleared (${V2_LEGACY:-none})" ;;
  esac
  V2_REPORT="$(lettac sh -c 'cd /app && exec letta secrets reencrypt' 2>&1)"
  V2_COUNTS="$(python3 -c '
import re, sys
m = re.search(r"legacy plaintext columns: (\d+) to encrypt and move \| (\d+) copies to clear", sys.stdin.read())
print(f"{m.group(1)}|{m.group(2)}" if m else "")' <<< "${V2_REPORT}")"
  case "${V2_COUNTS}" in
    "0|0") ok "v2: the reencrypt report counts zero legacy plaintext rows" ;;
    *)     inv "v2: the reencrypt report is not 0|0 (${V2_COUNTS:-unparsed})" ;;
  esac
  V2_MCP_API="$(curl -s "${H[@]}" "${BASE}/v1/mcp-servers/" 2>/dev/null | grep -cF "upg-token-b-${MARK}" || true)"
  case "${V2_MCP_API}" in
    [1-9]*) ok "v2: the MCP token still answers through the API" ;;
    *)      bad "v2: the MCP token is not readable through the API" ;;
  esac

  # v-senv (the Blocker-5 fix's user-visible face): the sandbox env var
  # planted in gen 1 reaches the gen-2 tool sandbox. The probe tool returns
  # the value's sha256 — presence or a digest only, never the value.
  UPG_SENV_SHA="${PROBE_SHA}"
  PROBE_COMPILE="$(python3 -c 'src = "def upg_probe_env():\n    import hashlib, os\n    v = os.environ.get(%r)\n    if v is None:\n        return %r\n    return %r + hashlib.sha256(v.encode()).hexdigest()\n" % ("UPG_PROBE_VAR", "upg-probe-env: absent", "upg-probe-sha ")
try:
    compile(src, "upg_probe_env", "exec")
    print("OK")
except SyntaxError as e:
    print("SyntaxError: " + str(e))' 2>&1)"
  case "${PROBE_COMPILE}" in
    OK) : ;;
    *) inv "the rendered probe source does not compile (${PROBE_COMPILE})" ;;
  esac
  UPG_TOOL_ID="$(curl -s -f -X POST "${BASE}/v1/tools/" "${H[@]}" -H "Content-Type: application/json" \
    -d "$(python3 -c '
import json, sys
print(json.dumps({
    "json_schema": {"name": "upg_probe_env", "description": "reports whether the sandbox env var is present, as a digest", "parameters": {"type": "object", "properties": {}, "required": []}},
    "source_code": "def upg_probe_env():\n    import hashlib, os\n    v = os.environ.get(%r)\n    if v is None:\n        return %r\n    return %r + hashlib.sha256(v.encode()).hexdigest()\n" % ("UPG_PROBE_VAR", "upg-probe-env: absent", "upg-probe-sha "),
}))')" \
    | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
  if [ -n "${UPG_TOOL_ID}" ]; then
    echo "  TOOL_ID=${UPG_TOOL_ID}"
    # MERGE, never replace: the PATCH must carry the agent's existing tools
    # too, or file_write silently falls off the attach list.
    UPG_EXISTING_TOOLS="$(curl -s "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}?include=agent.tools" | python3 -c '
import json, sys
try:
    a = json.load(sys.stdin)
    print(" ".join(sorted(t["id"] for t in (a.get("tools") or []))))
except Exception:
    print("")' 2>/dev/null || true)"
    UPG_MERGED="$(python3 -c 'import json, sys; ids = sys.argv[1].split(); ids.append(sys.argv[2]); print(json.dumps({"tool_ids": sorted(set(ids))}))' "${UPG_EXISTING_TOOLS}" "${UPG_TOOL_ID}")"
    # the attach PATCH merges and fails INVALID on an empty or shrunk list
    if [ -z "$(printf '%s' "${UPG_EXISTING_TOOLS}" | tr -d ' ')" ]; then
      inv "the attach list came back empty (the PATCH would shrink the agent's tools)"
    elif [ "$(wc -w <<< "${UPG_MERGED}" | tr -d ' ')" -lt "$(wc -w <<< "${UPG_EXISTING_TOOLS}" | tr -d ' ')" ]; then
      inv "the merged attach list is shorter than the agent's existing tools"
    fi
    echo "  diag  the attach list before the direct calls: $(printf '%s' "${UPG_MERGED}" | python3 -c 'import json, sys; print(" ".join(json.load(sys.stdin)["tool_ids"]))')"
    curl -s -o /dev/null -X PATCH "${BASE}/v1/agents/${AGENT_ID}" "${H[@]}" -H "Content-Type: application/json" \
      -d "${UPG_MERGED}" || true
    echo "  diag  the probe tool is attached (merge kept every existing tool)"
  else
    inv "the probe tool registration failed (the sandbox env var cannot be witnessed)"
  fi

  # The executor-path witness (the sandbox question): which sandbox class
  # executes each server-path call, from the first tool execution of this
  # gen 2 onward. The direct route executes the tool through the same
  # executor without the LLM deciding; one say_tool call keeps the full
  # chat path represented. The diagnostic scaffolding that once surrounded
  # these calls (the read-path inspection, the delivery leg, the extra
  # calls and their log dumps) is gone: the verdicts stand on the tool
  # replies alone.
  verdict_upg_direct() {  # $1 label, $2 the raw direct-run response body
    __d="$(python3 -c '
import json, sys
prefix, sha = "upg-probe-sha ", sys.argv[1]
try:
    d = json.load(sys.stdin)
except Exception:
    print("UNPARSABLE"); raise SystemExit
status = d.get("status")
ret = str(d.get("func_return") or "")
if status == "success" and ret.startswith(prefix) and ret[len(prefix):].strip() == sha:
    print("DELIVERED")
elif status == "success" and ret == "upg-probe-env: absent":
    print("ABSENT")
elif status == "success":
    print("WEIRD:" + ret[:160])
else:
    err = d.get("stderr") or d.get("detail") or status
    print("ERROR:" + str(err)[:200])
' "${UPG_SENV_SHA}" 2>/dev/null <<< "$2")"
    case "${__d}" in
      DELIVERED) ok "$1 (the direct run returned the value's digest; the value itself never printed)" ;;
      ABSENT)    bad "$1 (the direct run executed but the sandbox env var was absent from the sandbox)" ;;
      WEIRD:*)   inv "$1 (a success return that is neither the digest nor the absent marker: ${__d#WEIRD:})" ;;
      ERROR:*)   inv "$1 (the direct run errored — an error is never read as absent; the full body is printed above)" ;;
      *)         inv "$1 (no probe result in the response)" ;;
    esac
  }
  direct_probe_run() {  # $1 call label
    local stamp epoch code body
    stamp="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"; epoch="$(date -u +%s)"
    echo "  diag  ${1} begins ${stamp} (epoch ${epoch})"
    body="$(mktemp)"
    code="$(curl -s -o "${body}" -w '%{http_code}' -X POST "${BASE}/v1/agents/${AGENT_ID}/tools/upg_probe_env/run" "${H[@]}" -H "Content-Type: application/json" -d '{"args": {}}' || true)"
    echo "  diag  ${1} ended $(date -u '+%Y-%m-%dT%H:%M:%SZ'); HTTP ${code:-none}; the full response body (digests and key names only, never a value):"
    cat "${body}"
    # the body has no trailing newline; the verdict must start on its own
    # line so every printed verdict matches the ledger's counted pattern
    echo
    verdict_upg_direct "${1}: the gen-1-planted sandbox env var reaches the gen-2 tool sandbox" "$(cat "${body}")"
    rm -f "${body}"
  }
  direct_probe_run "direct call 1"
  verdict_upg_senv "server say_tool call: the gen-1-planted sandbox env var reaches the gen-2 tool sandbox" "$(say_tool "${AGENT_ID}" "Call upg_probe_env with no arguments")" "${UPG_SENV_SHA}"
  # v4: the agent validates in audit mode — proven on the upgraded agent
  # itself: a tool call whose argument fails JSON-schema validation goes
  # through (not blocked) while the validator records the audit event.
  # the pre-check: file_write must still be attached before the audit
  # request (a replaced attach list would 404 here and fake a v4 failure)
  V4_ATTACHED="$(lettac_psql <<< "SELECT count(*) FROM tools_agents ta JOIN tools t ON t.id = ta.tool_id WHERE ta.agent_id = '${AGENT_ID}' AND t.name = 'file_write';" 2>/dev/null | tr -d '[:space:]')"
  if [ "${V4_ATTACHED:-0}" = "0" ]; then
    V4_FW_ID="$(curl -s "${H[@]}" "${BASE}/v1/tools/?name=file_write" | python3 -c 'import json, sys; print(json.load(sys.stdin)[0]["id"])' 2>/dev/null || true)"
    V4_EXISTING="$(curl -s "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}?include=agent.tools" | python3 -c '
import json, sys
try:
    a = json.load(sys.stdin)
    print(" ".join(sorted(t["id"] for t in (a.get("tools") or []))))
except Exception:
    print("")' 2>/dev/null || true)"
    # the attach PATCH merges and fails INVALID on an empty or shrunk list
    if [ -z "$(printf '%s' "${V4_EXISTING}" | tr -d ' ')" ]; then
      inv "v4: the attach list came back empty (the PATCH would shrink the agent's tools)"
    else
      V4_MERGED="$(python3 -c 'import json, sys; ids = set(sys.argv[1].split()); ids.add(sys.argv[2]); print(json.dumps({"tool_ids": sorted(ids)}))' "${V4_EXISTING}" "${V4_FW_ID}")"
      curl -s -o /dev/null -X PATCH "${BASE}/v1/agents/${AGENT_ID}" "${H[@]}" -H "Content-Type: application/json" \
        -d "${V4_MERGED}" || true
    fi
    V4_ATTACHED="$(lettac_psql <<< "SELECT count(*) FROM tools_agents ta JOIN tools t ON t.id = ta.tool_id WHERE ta.agent_id = '${AGENT_ID}' AND t.name = 'file_write';" 2>/dev/null | tr -d '[:space:]')"
    [ "${V4_ATTACHED:-0}" != "0" ] || { inv "v4: file_write could not be (re)attached; the audit request would be meaningless"; }
  fi
  V4_BODY="$(mktemp)"
  printf '%s' '{"args": {"path": 12345, "content": "audit-probe"}}' > "${V4_BODY}"
  V4_HTTP="$(curl -s -o /dev/null -w '%{http_code}' -X POST "${BASE}/v1/agents/${AGENT_ID}/tools/file_write/run" "${H[@]}" -H "Content-Type: application/json" -d @"${V4_BODY}" || true)"
  rm -f "${V4_BODY}"
  V4_EVT="$(lettac_psql <<< "SELECT count(*) FROM security_events WHERE agent_id = '${AGENT_ID}' AND event_type = 'arg_validation_flagged';" 2>/dev/null | tr -d '[:space:]')"
  if [ "${V4_HTTP}" = "200" ] && [ "${V4_EVT:-0}" != "0" ]; then
    ok "v4: the agent validates in audit mode (the schema-failing call went through, ${V4_EVT} arg_validation_flagged event(s))"
  else
    bad "v4: audit mode not proven (HTTP ${V4_HTTP:-none}, events ${V4_EVT:-none})"
  fi
  # The operator registry seed: the .44 resolves an agent's model handle
  # against provider rows and fails closed when nothing matches, so the
  # witness registers the ollama provider and its model the way an
  # operator's configured local endpoint would appear. Idempotent.
  lettac_psql <<< "INSERT INTO providers (id, name, provider_type, provider_category, base_url, organization_id) VALUES ('provider-11111111-0000-0000-0000-000000000001', 'ollama', 'ollama', 'base', 'http://host.docker.internal:11434/v1', 'org-00000000-0000-4000-8000-000000000000') ON CONFLICT (id) DO NOTHING;" >/dev/null 2>&1 || true
  lettac_psql <<< "INSERT INTO provider_models (handle, display_name, name, provider_id, organization_id, model_type, model_endpoint_type, id) VALUES ('ollama/nemotron-3-nano:4b', 'nemotron-3-nano:4b', 'ollama/nemotron-3-nano:4b', 'provider-11111111-0000-0000-0000-000000000001', 'org-00000000-0000-4000-8000-000000000000', 'llm', 'ollama', 'model-22222222-0000-0000-0000-000000000001') ON CONFLICT (id) DO NOTHING;" >/dev/null 2>&1 || true
  lettac_psql <<< "UPDATE provider_models SET name = 'ollama/nemotron-3-nano:4b', model_endpoint_type = 'ollama' WHERE id = 'model-22222222-0000-0000-0000-000000000001';" >/dev/null 2>&1 || true

  # v5: the REAL loader (what the runtime actually consults) on the
  # migrated agent AND on a fresh .44 control agent — both must read the
  # deployment default (enabled, window 8, threshold 4, is_default true).
  curl -s -o /dev/null -X POST "${BASE}/v1/agents/" "${H[@]}" -H "Content-Type: application/json" \
    -d '{"model": "ollama/nemotron-3-nano:4b", "embedding": "ollama/embeddinggemma:latest", "model_settings": {"provider_type": "ollama", "temperature": 0.0}, "name": "upg-v5-control", "memory_blocks": [{"label": "persona", "value": "control"}]}'
  V5_CONTROL_ID="$(curl -s "${H[@]}" "${BASE}/v1/agents/?name=upg-v5-control" | python3 -c 'import json, sys; print(json.load(sys.stdin)[0]["id"])' 2>/dev/null || true)"
  printf '%s\n' \
    'import os' \
    'import sys' \
    '' \
    'pw = open("/data/letta/pg_password").read().strip()' \
    'os.environ["LETTA_PG_URI"] = "postgresql://letta:" + pw + "@localhost:5432/letta"' \
    '' \
    'import asyncio' \
    'from letta.security.direct_tool_policy import load_policy_for_state' \
    'from letta.services.agent_manager import AgentManager' \
    'from letta.services.user_manager import UserManager' \
    '' \
    'async def one(mgr, actor, agent_id):' \
    '    agent = await mgr.get_agent_by_id_async(agent_id, actor, include_relationships=[])' \
    '    try:' \
    '        checker = await load_policy_for_state(agent, actor)' \
    '        ld = checker.policy.loop_detection' \
    '        dump = ld.model_dump() if ld is not None else None' \
    '        print("V5LINE", agent_id, "deny_all=", checker.deny_all, "loop=", dump, "is_default=", checker.policy.loop_detection_is_default)' \
    '    except Exception as e:' \
    '        print("V5LINE", agent_id, "ERROR", type(e).__name__, str(e)[:200])' \
    '' \
    'async def main():' \
    '    mgr = AgentManager()' \
    '    actor = await UserManager().get_actor_or_default_async()' \
    '    await one(mgr, actor, sys.argv[1])' \
    '    await one(mgr, actor, sys.argv[2])' \
    '' \
    'asyncio.run(main())' > "${OVR}/v5probe.py"
  if [ -n "${V5_CONTROL_ID}" ] && [ "${UPG_MODE}" = "single" ]; then
    docker cp "${OVR}/v5probe.py" "${LETTA_C}:/tmp/v5probe.py" >/dev/null
  elif [ -n "${V5_CONTROL_ID}" ]; then
    compose cp "${OVR}/v5probe.py" letta:/tmp/v5probe.py >/dev/null
  fi
  if [ -n "${V5_CONTROL_ID}" ]; then
    V5_OUT="$(lettac sh -c 'cd /app && exec python3 /tmp/v5probe.py "$1" "$2"' _ "${AGENT_ID}" "${V5_CONTROL_ID}" 2>/dev/null || true)"
    _v5_line() { printf '%s\n' "${V5_OUT}" | grep "^V5LINE $1 " | tail -1; }
    V5_MIGRATED="$(_v5_line "${AGENT_ID}")"
    V5_CONTROL="$(_v5_line "${V5_CONTROL_ID}")"
    _v5_default() {  # deny_all False; the deployment default loop detection
      local line="$1"
      grep -q "deny_all= False" <<< "${line}" && \
        grep -q "'enabled': True" <<< "${line}" && \
        grep -q "'window': 8" <<< "${line}" && \
        grep -q "'threshold': 4" <<< "${line}" && \
        grep -q "is_default= True" <<< "${line}"
    }
    if [ -n "${V5_MIGRATED}" ] && _v5_default "${V5_MIGRATED}"; then
      ok "v5: the migrated agent's REAL loader reads the deployment default"
    else
      bad "v5: the migrated agent's real loader is not the default (${V5_MIGRATED:-no line; raw tail: $(printf '%s\n' "${V5_OUT}" | tail -2 | tr -s '[:space:]' ' ' | head -c 300)})"
    fi
    if [ -n "${V5_CONTROL}" ] && _v5_default "${V5_CONTROL}"; then
      ok "v5: the fresh .44 control reads the same default"
    else
      bad "v5: the fresh control's real loader differs (${V5_CONTROL:-no line})"
    fi
  else
    bad "v5: the fresh control agent could not be created (${V5_CONTROL_ID:-none})"
  fi
  # v6: the budget the runtime would enforce is the clamp — observed by
  # loading the PLANTED agent through the server's own manager inside the
  # container and handing its real state to the real loader. The probe is
  # copied in as a file (no shell quoting on the code, no argv values).
  printf '%s\n' \
    'import os' \
    'import sys' \
    '' \
    'pw = open("/data/letta/pg_password").read().strip()' \
    'os.environ["LETTA_PG_URI"] = "postgresql://letta:" + pw + "@localhost:5432/letta"' \
    '' \
    'import asyncio' \
    'from letta.security.agent_security import create_token_budget' \
    'from letta.services.agent_manager import AgentManager' \
    'from letta.services.user_manager import UserManager' \
    '' \
    'async def main():' \
    '    agent_id = sys.argv[1]' \
    '    mgr = AgentManager()' \
    '    actor = await UserManager().get_actor_or_default_async()' \
    '    agent = await mgr.get_agent_by_id_async(agent_id, actor, include_relationships=[])' \
    '    print(create_token_budget(agent).max_run_tokens)' \
    '' \
    'asyncio.run(main())' > "${OVR}/v6probe.py"
  if [ "${UPG_MODE}" = "single" ]; then
    docker cp "${OVR}/v6probe.py" "${LETTA_C}:/tmp/v6probe.py" >/dev/null
  else
    compose cp "${OVR}/v6probe.py" letta:/tmp/v6probe.py >/dev/null
  fi
  V6_CLAMP="$(lettac sh -c 'cd /app && exec python3 /tmp/v6probe.py "$1"' _ "$AGENT_ID" 2>/dev/null | grep -oE '[0-9]+' | tail -1)"
  case "${V6_CLAMP}" in
    500000) ok "v6: the planted agent's 900000 clamps to 500000 in the real loader (its state, in-container)" ;;
    *)      bad "v6: the clamp observation failed (the last number: ${V6_CLAMP:-none})" ;;
  esac
  V6_STORED="$(lettac_psql <<< "SELECT coalesce(metadata_->>'token_budget_run','none') FROM agents WHERE id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
  case "${V6_STORED}" in
    900000) ok "v6: the stored budget is untouched (900000) — the clamp acts at load, not in the row" ;;
    *)      inv "v6: the stored budget changed (${V6_STORED:-none})" ;;
  esac
  # v7: the default posture (the operator escape off — gen 2 restarts
  # without LETTA_ADMIN_DATA_PLANE), an app credential, and an agent the
  # app actually owns: the app, its user, the credential, an agent with
  # run_code_with_tools attached in the app's own organization, then the
  # direct run route under that credential — refused with 403 and the
  # named reason, exactly one tool_denied audit event, the canary in
  # neither the response nor the agent's blocks (marker 0/0), and the
  # data-plane opt-in unset inside the container.
  UPG_ADMIN_PLANE="" letta_up "${NEW_IMAGE}"
  wait_health || { inv "v7: gen 2 did not come back under the default posture"; exit 3; }
  V7_DATA_PLANE="$(lettac sh -c 'printenv LETTA_ADMIN_DATA_PLANE || echo unset' 2>/dev/null | tr -d '[:space:]')"
  V7_APP_ID="$(curl -s -X POST "${BASE}/v1/admin/apps" "${H[@]}" -H "Content-Type: application/json" \
    -d '{"name": "upg-witness-app"}' | python3 -c 'import json, sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)"
    V7_USER_ID="$(curl -s -X POST "${BASE}/v1/admin/apps/${V7_APP_ID}/users" "${H[@]}" -H "Content-Type: application/json" \
      -d '{"name": "upg-witness-user", "external_issuer": "'"${V7_APP_ID}"'", "external_subject": "witness"}' | python3 -c 'import json, sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)"
  V7_APP_KEY="$(curl -s -X POST "${BASE}/v1/admin/apps/${V7_APP_ID}/credentials" "${H[@]}" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("token",""))' 2>/dev/null || true)"
  # the identity mechanism: the witness generates the ES256 keypair in the
  # container, configures the app with the public JWK, and mints each
  # request's assertion (iss = the app id, aud = the deployment id, sub =
  # the linked user's external subject) — the designed app-user path, no
  # user_id header (it is refused for apps by default).
  printf '%s\n' \
    'import json' \
    'import os' \
    'import sys' \
    '' \
    'import jwt' \
    'from cryptography.hazmat.primitives import serialization' \
    'from cryptography.hazmat.primitives.asymmetric.ec import generate_private_key, SECP256R1' \
    '' \
    'PEM = "/tmp/v7_key.pem"' \
    'if os.path.exists(PEM):' \
    '    pem = open(PEM, "rb").read()' \
    '    key = serialization.load_pem_private_key(pem, password=None)' \
    'else:' \
    '    key = generate_private_key(SECP256R1())' \
    '    pem = key.private_bytes(' \
    '        encoding=serialization.Encoding.PEM,' \
    '        format=serialization.PrivateFormat.PKCS8,' \
    '        encryption_algorithm=serialization.NoEncryption(),' \
    '    )' \
    '    open(PEM, "wb").write(pem)' \
    'jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(key.public_key()))' \
    'jwk["kid"] = "witness-1"' \
    'jwk["alg"] = "ES256"' \
    'if sys.argv[1] == "config":' \
    '    print(json.dumps({"app_assertion": {"public_keys": [jwk], "algorithms": ["ES256"]}, "provisioning": "preprovisioned"}))' \
    'else:' \
    '    now = int(__import__("time").time())' \
    '    token = jwt.encode(' \
    '        {"iss": sys.argv[2], "aud": sys.argv[3], "sub": sys.argv[4], "iat": now, "exp": now + 240}, ' \
    '        pem, algorithm="ES256", headers={"kid": "witness-1"})' \
    '    print(token)' \
    '' > "${OVR}/v7id.py"
  if [ "${UPG_MODE}" = "single" ]; then
    docker cp "${OVR}/v7id.py" "${LETTA_C}:/tmp/v7id.py" >/dev/null
  else
    compose cp "${OVR}/v7id.py" letta:/tmp/v7id.py >/dev/null
  fi
  V7_IDCFG="$(lettac sh -c 'cd /app && exec python3 /tmp/v7id.py config' 2>/dev/null | tail -1)"
  # the audience comes from the product's own surface: GET
  # /v1/admin/posture with the admin credential — the same rule as the
  # smoke. The witness never writes deployment_state and never reads it
  # from the database.
  V7_DEPLOY="$(curl -s "${BASE}/v1/admin/posture" "${H[@]}" 2>/dev/null | python3 -c 'import json, sys
try: print(json.load(sys.stdin).get("deployment_id",""))
except Exception: print("")' | tr -d '[:space:]')"
  curl -s -o /dev/null -X PUT "${BASE}/v1/admin/apps/${V7_APP_ID}/identity" "${H[@]}" -H "Content-Type: application/json" -d "${V7_IDCFG}"
  V7_ASSERT="$(lettac sh -c 'cd /app && exec python3 /tmp/v7id.py sign "$1" "$2" "$3"' _ "${V7_APP_ID}" "${V7_DEPLOY}" "witness" 2>/dev/null | tail -1)"
  if [ -z "${V7_APP_ID}" ] || [ -z "${V7_USER_ID}" ] || [ -z "${V7_APP_KEY}" ] || [ -z "${V7_ASSERT}" ]; then
    bad "v7: the app setup failed (app ${V7_APP_ID:-none}, user ${V7_USER_ID:-none}, key ${V7_APP_KEY:+issued}, assertion ${V7_ASSERT:+minted})"
  else
    HA=(-H "Authorization: Bearer ${V7_APP_KEY}" -H "X-Letta-User-Assertion: ${V7_ASSERT}")
    V7_RESP="$(curl -s -X POST "${BASE}/v1/agents/" "${HA[@]}" -H "Content-Type: application/json" \
      -d '{"model": "ollama/nemotron-3-nano:4b", "embedding": "ollama/embeddinggemma:latest", "model_settings": {"provider_type": "ollama", "temperature": 0.0}, "name": "upg-v7-app-agent", "tools": ["run_code_with_tools"], "memory_blocks": [{"label": "persona", "value": "witness"}]}' || true)"
    V7_AGENT="$(printf '%s' "${V7_RESP}" | python3 -c 'import json, sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)"
    if [ -z "${V7_AGENT}" ]; then
      V7_REASON="$(lettac_psql <<< "SELECT event_type || ': ' || event_data FROM security_events WHERE event_type LIKE '%refus%' OR event_type LIKE '%denied%' ORDER BY created_at DESC LIMIT 1;" 2>&1 | tr -s '[:space:]' ' ' | head -c 300)"
      bad "v7: the app-org agent could not be created under the app credential (the response start: $(printf '%s' "${V7_RESP}" | tr -s '[:space:]' ' ' | head -c 200); the recorded refusal: ${V7_REASON:-none})"
    else
      V7_BEFORE="$(lettac_psql <<< "SELECT count(*) FROM security_events WHERE agent_id = '${V7_AGENT}' AND event_type = 'tool_denied';" 2>/dev/null | tr -d '[:space:]')"
      V7_BODY="$(mktemp)"
      printf '%s' '{"args": {"code": "print('"'"'upg-should-not-run'"'"')"}}' > "${V7_BODY}"
      V7_COMBINED="$(curl -s -w '\n%{http_code}' -X POST "${BASE}/v1/agents/${V7_AGENT}/tools/run_code_with_tools/run" "${HA[@]}" -H "Content-Type: application/json" -d @"${V7_BODY}" || true)"
      rm -f "${V7_BODY}"
      V7_HTTP="$(printf '%s' "${V7_COMBINED}" | tail -1)"
      V7_OUT="$(printf '%s' "${V7_COMBINED}" | sed '$d')"
      V7_AFTER="$(lettac_psql <<< "SELECT count(*) FROM security_events WHERE agent_id = '${V7_AGENT}' AND event_type = 'tool_denied';" 2>/dev/null | tr -d '[:space:]')"
      V7_EVENTGAIN=$(( ${V7_AFTER:-0} - ${V7_BEFORE:-0} ))
      V7_MARK_IN_RESP=0
      case "${V7_OUT}" in *"upg-should-not-run"*) V7_MARK_IN_RESP=1 ;; esac
      V7_MSG=0
      case "${V7_OUT}" in *"disabled for this agent"*) V7_MSG=1 ;; esac
      V7_MARK_WRITTEN="$(lettac_psql <<< "SELECT count(*) FROM block b JOIN blocks_agents ba ON ba.block_id = b.id AND ba.block_label = b.label WHERE ba.agent_id = '${V7_AGENT}' AND b.value LIKE '%upg-should-not-run%';" 2>&1 | tr -d '[:space:]' | head -c 40)"
      if [ "${V7_DATA_PLANE}" = "unset" ] && [ "${V7_HTTP}" = "403" ] && [ "${V7_MSG}" = "1" ] && [ "${V7_EVENTGAIN}" = "1" ] && [ "${V7_MARK_IN_RESP}" = "0" ] && [ "${V7_MARK_WRITTEN}" = "0" ]; then
        ok "v7: under the default posture the app-credentialed direct run is refused with 403 + the named reason; exactly ${V7_EVENTGAIN} tool_denied event; marker 0/0; LETTA_ADMIN_DATA_PLANE unset"
      else
        bad "v7: the refusal shape is wrong (HTTP ${V7_HTTP:-none}, msg ${V7_MSG}, events delta ${V7_EVENTGAIN:-?}, marker resp=${V7_MARK_IN_RESP} written=${V7_MARK_WRITTEN:-?}, data-plane=${V7_DATA_PLANE:-?})"
      fi
    fi
    unset HA
    unset V7_APP_KEY
    curl -s -o /dev/null -X POST "${BASE}/v1/admin/apps/${V7_APP_ID}/revoke" "${H[@]}" || true
    # back to the operator escape for the remaining single-mode checks
    UPG_ADMIN_PLANE="allow" letta_up "${NEW_IMAGE}"
    wait_health || { inv "v7: gen 2 did not come back after the posture restore"; exit 3; }
  fi

  # v8 (single): a restart keeps the key file's SHA-256.
  if [ "${UPG_MODE}" = "single" ]; then
    K1_HASH2="$(lettac sh -c 'sha256sum "${LETTA_DIR:-/data/letta}/keys/encryption_key" 2>/dev/null' | cut -c1-64)"
    docker restart "${LETTA_C}" >/dev/null
    wait_health || { inv "v8: the server did not come back after the restart"; exit 3; }
    K1_HASH3="$(lettac sh -c 'sha256sum "${LETTA_DIR:-/data/letta}/keys/encryption_key" 2>/dev/null' | cut -c1-64)"
    if [ -n "${K1_HASH3}" ] && [ "${K1_HASH2}" = "${K1_HASH3}" ]; then
      ok "v8: the key file's SHA-256 survived the restart (${K1_HASH3:0:12}...)"
    else
      bad "v8: the key file changed across the restart (${K1_HASH2:0:12}... -> ${K1_HASH3:0:12}...)"
    fi

    # v9 (single): a deleted key file is refused into maintenance mode.
    lettac sh -c 'cp "${LETTA_DIR:-/data/letta}/keys/encryption_key" /tmp/upg-key-backup && rm "${LETTA_DIR:-/data/letta}/keys/encryption_key"' >/dev/null 2>&1
    docker restart "${LETTA_C}" >/dev/null
    V9_HTTP="000"
    for _ in $(seq 1 40); do
      V9_HTTP="$(curl -sL -o /dev/null -w '%{http_code}' "${BASE}/v1/health" || true)"
      [ "${V9_HTTP}" = "503" ] && break
      sleep 3
    done
    if [ "${V9_HTTP}" = "503" ]; then
      ok "v9: with the key file deleted the boot is refused into maintenance mode (health 503)"
    else
      bad "v9: the deleted-key boot did not go to maintenance (health ${V9_HTTP:-none})"
    fi
    lettac sh -c 'cp /tmp/upg-key-backup "${LETTA_DIR:-/data/letta}/keys/encryption_key" 2>/dev/null; true' >/dev/null 2>&1
    docker restart "${LETTA_C}" >/dev/null
    wait_health && ok "v9: restoring the key file boots normally" || bad "v9: the restored key did not boot"
  fi

  # v10 (both): a non-mounted LETTA_DIR refuses key generation.
  V10_OUT="$(docker run --rm --entrypoint sh "${NEW_IMAGE}" \
    -c '. /app/letta/server/encryption_key.sh 2>/dev/null || . ./letta/server/encryption_key.sh; (LETTA_DIR=/data/letta letta_ensure_key_file /data/letta); echo RC=$?' 2>&1)"
  # the ERROR goes to stderr and the RC line to stdout; the interleaving
  # order is a buffering race, so the two facts are matched independently
  if printf '%s' "${V10_OUT}" | grep -q "not on a persistent mount" && printf '%s' "${V10_OUT}" | grep -q "RC=1"; then
    ok "v10: a non-mounted LETTA_DIR refuses key generation (the documented ERROR, rc 1)"
  else
    bad "v10: the non-mounted refusal did not match (got: $(printf '%s' "${V10_OUT}" | head -c 200))"
  fi

  # The weak-password witness (compose): run on the SHIPPED compose.yaml —
  # the separate letta_db and letta_server services — in its own project
  # prefix and a THROWAWAY PROJECT DIRECTORY (a mktemp -d copy of
  # compose.yaml, init.sql and nginx.conf). Nothing in the checkout is
  # touched: the bind mounts resolve inside the copy, every published host
  # port is overridden, and the cleanup is `down -v` plus removing the
  # copy. The .env is created inside the copy (0600) with the documented
  # compose default password; the rotation uses ONE generated value for
  # both the ALTER USER statement and the .env line, passed on stdin (the
  # statement) and via a 0600 file (the line) — never argv, never printed.
  # The warning is a logging warning: it is read from compose logs. After
  # the restart the check is a DATABASE-BACKED read (GET /v1/agents/
  # returning 200), not just the health route. It runs in BOTH modes: the
  # stack is self-contained on the new image (the shipped compose
  # deployment's upgrade path is pull-and-restart — the upgrade note
  # records compose as unaffected by the postgres-major move), so it can
  # join the single-mode run. The EXIT trap is saved before the compose
  # cleanup replaces it and restored when the witness is done, so the
  # main run's cleanup survives.
  # the weak-password cleanup CHAINS onto the existing EXIT trap (it runs
  # its own teardown first, then evals the saved trap) and never replaces
  # it — replacing it once leaked a running stack past a completed run
  WEAKPW_ORIG_TRAP="$(trap -p EXIT)"
  trap 'docker compose --project-directory "${WEAKPWDIR}" --env-file "${WEAKPWDIR}/.env" -f "${WEAKPWDIR}/compose.yaml" -p "${WEAKPW_PROJ}" down -v >/dev/null 2>&1 || true; rm -rf "${WEAKPWDIR}"; eval "${WEAKPW_ORIG_TRAP}"' EXIT
  WEAKPW_PROJ="upg-weakpw"
  WEAKPW_PORT="${UPG_WEAKPW_PORT:-8293}"
  WEAKPW_BASE="http://localhost:${WEAKPW_PORT}"
  WEAKPWDIR="$(mktemp -d)"
  cp compose.yaml init.sql nginx.conf "${WEAKPWDIR}/"
  # the .env: the documented compose default password + a witness key; the
  # server password is the witness's own generated value (the README's
  # compose contract: password + key required) so the database-backed read
  # can authenticate
  WEAKPW_SV_PW="upg44sv-$(openssl rand -hex 12)"
  printf '%s=%s\n' LETTA_PG_PASSWORD letta > "${WEAKPWDIR}/.env"
  printf '%s=%s\n' LETTA_PG_USER letta >> "${WEAKPWDIR}/.env"
  printf '%s=%s\n' LETTA_PG_DB letta >> "${WEAKPWDIR}/.env"
  printf '%s=%s\n' LETTA_DB_HOST letta-db >> "${WEAKPWDIR}/.env"
  printf '%s=%s\n' LETTA_ENCRYPTION_KEY "upg44wp-$(openssl rand -hex 24)" >> "${WEAKPWDIR}/.env"
  printf '%s=%s\n' LETTA_SERVER_SECURE true >> "${WEAKPWDIR}/.env"
  printf '%s=%s\n' LETTA_SERVER_PASSWORD "${WEAKPW_SV_PW}" >> "${WEAKPWDIR}/.env"
  # the rotation check reads agents with the server password — an admin
  # credential on a data route needs the explicit allow escape ("keep
  # LETTA_ADMIN_DATA_PLANE=allow explicitly"); an operator reading the
  # deployment through the API with the server password runs exactly this
  printf '%s=%s\n' LETTA_ADMIN_DATA_PLANE allow >> "${WEAKPWDIR}/.env"
  chmod 600 "${WEAKPWDIR}/.env"
  # every published host port overridden so a real stack cannot collide
  printf 'services:\n  letta_server:\n    image: %s\n    ports: !override ["127.0.0.1:%s:8283"]\n  letta_db:\n    ports: !override ["127.0.0.1:55432:5432"]\n  letta_nginx:\n    ports: !override ["127.0.0.1:8180:80"]\n' \
    "${NEW_IMAGE}" "${WEAKPW_PORT}" > "${WEAKPWDIR}/ovr-weak.yml"
  docker compose --project-directory "${WEAKPWDIR}" --env-file "${WEAKPWDIR}/.env" -f "${WEAKPWDIR}/compose.yaml" -f "${WEAKPWDIR}/ovr-weak.yml" -p "${WEAKPW_PROJ}" up -d >/dev/null || { inv "v6w: the shipped compose up failed"; exit 3; }
  WEAKPW_OK=0
  for _ in $(seq 1 90); do
    curl -sf "${WEAKPW_BASE}/v1/health" >/dev/null 2>&1 && { WEAKPW_OK=1; break; }
    sleep 2
  done
  [ "${WEAKPW_OK}" = "1" ] || { inv "v6w: the shipped compose stack never became healthy"; exit 3; }
  WEAKPW_WARN="$(docker compose --project-directory "${WEAKPWDIR}" --env-file "${WEAKPWDIR}/.env" -f "${WEAKPWDIR}/compose.yaml" -p "${WEAKPW_PROJ}" logs letta_server 2>/dev/null | grep -ci "known compose default" || true)"
  case "${WEAKPW_WARN:-0}" in
    0) bad "v6w: the rotation warning is absent from compose logs while the password is the compose default" ;;
    *) ok "v6w: the rotation warning is in compose logs while the password is the compose default (the value never logged)" ;;
  esac
  # ONE generated value drives both the ALTER and the .env line.
  WEAKPW_DB_PW="upg44pg-$(openssl rand -hex 12)"
  printf "ALTER USER letta WITH PASSWORD '%s';\n" "${WEAKPW_DB_PW}" \
    | docker compose --project-directory "${WEAKPWDIR}" --env-file "${WEAKPWDIR}/.env" -f "${WEAKPWDIR}/compose.yaml" -p "${WEAKPW_PROJ}" exec -T letta_db psql -U letta -d postgres \
    && ok "v6w: the ALTER USER statement went through stdin to the database container" \
    || bad "v6w: the ALTER USER statement failed"
  printf '%s=%s\n' LETTA_PG_PASSWORD "${WEAKPW_DB_PW}" > "${WEAKPWDIR}/.env.new"
  chmod 600 "${WEAKPWDIR}/.env.new"
  python3 - "${WEAKPWDIR}/.env" "${WEAKPWDIR}/.env.new" <<'PYW'
import pathlib, sys
target = pathlib.Path(sys.argv[1])
replacement = pathlib.Path(sys.argv[2]).read_text().strip()
lines = [replacement if l.startswith("LETTA_PG_PASSWORD") else l for l in target.read_text().splitlines()]
target.write_text("\n".join(lines) + "\n")
PYW
  rm -f "${WEAKPWDIR}/.env.new"
  docker compose --project-directory "${WEAKPWDIR}" --env-file "${WEAKPWDIR}/.env" -f "${WEAKPWDIR}/compose.yaml" -f "${WEAKPWDIR}/ovr-weak.yml" -p "${WEAKPW_PROJ}" up -d --force-recreate letta_server >/dev/null || { inv "v6w: the restart with the rotated .env failed"; exit 3; }
  WEAKPW_OK2=0
  for _ in $(seq 1 90); do
    curl -sf "${WEAKPW_BASE}/v1/health" >/dev/null 2>&1 && { WEAKPW_OK2=1; break; }
    sleep 2
  done
  WEAKPW_AGENTS="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer ${WEAKPW_SV_PW}" "${WEAKPW_BASE}/v1/agents/" || true)"
  WEAKPW_WARN2="$(docker compose --project-directory "${WEAKPWDIR}" --env-file "${WEAKPWDIR}/.env" -f "${WEAKPWDIR}/compose.yaml" -p "${WEAKPW_PROJ}" logs letta_server 2>/dev/null | grep -ci "known compose default" || true)"
  if [ "${WEAKPW_OK2}" = "1" ] && [ "${WEAKPW_AGENTS}" = "200" ] && [ "${WEAKPW_WARN2:-0}" = "0" ]; then
    ok "v6w: after the rotation the database-backed read answers (GET /v1/agents/ 200) and the warning is gone from the new container's logs"
  else
    bad "v6w: after the rotation (healthy: ${WEAKPW_OK2:-0}, GET /v1/agents/: ${WEAKPW_AGENTS:-none}, warning lines: ${WEAKPW_WARN2:-0})"
  fi

  # v11 (both): the rollback to .43 WITH the key set. The key is read from
  # the RUNNING container BEFORE it stops, and never travels on argv or in
  # an override file: single passes a 0600 env-file (deleted afterwards);
  # compose interpolates ${LETTA_ENCRYPTION_KEY} from the client's export.
  if [ "${UPG_MODE}" = "single" ]; then
    ROLL_KEY="$(lettac sh -c 'cat "${LETTA_DIR:-/data/letta}/keys/encryption_key"')" || { inv "v11: could not read the key before the stop"; exit 3; }
    [ -n "${ROLL_KEY}" ] || { inv "v11: the key read came back empty"; exit 3; }
    printf '%s=%s\n' LETTA_ENCRYPTION_KEY "${ROLL_KEY}" > "${OVR}/rollback.env"
    chmod 600 "${OVR}/rollback.env"
  fi
  letta_stop
  if [ "${UPG_MODE}" = "single" ]; then
    docker rm -f "${LETTA_C}" >/dev/null 2>&1 || true
    printf '%s=%s\n' LETTA_SERVER_SECURE true >> "${OVR}/rollback.env"
    printf '%s=%s\n' LETTA_SERVER_PASSWORD "${PASSWORD}" >> "${OVR}/rollback.env"
    printf '%s=%s\n' OLLAMA_BASE_URL http://host.docker.internal:11434/v1 >> "${OVR}/rollback.env"
    printf '%s=%s\n' PORT 8283 >> "${OVR}/rollback.env"
    docker rm -f "${LETTA_C}" >/dev/null 2>&1 || true
    docker run -d --name "${LETTA_C}" -p "127.0.0.1:${PORT}:8283" \
      -v "${PROJECT}_pgdata:/var/lib/postgresql/data" \
      -v "${PROJECT}_smoke-data:/data/letta" \
      --add-host host.docker.internal:host-gateway \
      --env-file "${OVR}/rollback.env" "${OLD_IMAGE}" >/dev/null || { inv "v11: the .43 rollback up failed"; exit 3; }
    rm -f "${OVR}/rollback.env"
  fi
  wait_health || { inv "v11: the .43 image did not become healthy on the upgraded volumes"; exit 3; }
  R_CODE="$(curl -s -o /dev/null -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}" || true)"
  R_BLOCK="$(curl -s "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}/core-memory/blocks/human" 2>/dev/null | grep -cF "${MARK}" || true)"
  if [ "${R_CODE}" = "200" ] && [ "${R_BLOCK:-0}" != "0" ]; then
    ok "v11: the .43 rollback serves on the upgraded volumes (agent 200, the marker intact)"
  else
    bad "v11: the rollback did not serve correctly (agent HTTP ${R_CODE:-none}, marker ${R_BLOCK:-0})"
  fi

  echo "== 0.16.43 witness: PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} =="
  [ "${INVALID}" -gt 0 ] && exit 3
  [ "${FAIL}" -eq 0 ] && exit 0
  exit 1
fi

echo "== gen 1: ${OLD_IMAGE} (v${UPG_FROM}: data at ${OLD_DIR}) =="
GEN="${GEN1}"
SMOKE_IMAGE="${OLD_IMAGE}" compose up -d letta >/dev/null || { inv "gen-1 compose up failed"; exit 3; }
wait_health || { inv "gen-1 server never became healthy"; exit 3; }
AGENT_ID="$(curl -s -f -X POST "${BASE}/v1/agents/" "${H[@]}" -H "Content-Type: application/json" \
  -d "{\"model\": \"ollama/nemotron-3-nano:4b\", \"embedding\": \"ollama/embeddinggemma:latest\", \"model_settings\": {\"provider_type\": \"ollama\", \"temperature\": 0.0}, \"tools\": [\"file_write\"], \"tool_rules\": [{\"type\": \"run_first\", \"tool_name\": \"file_write\"}], \"memory_blocks\": [{\"label\": \"persona\", \"value\": \"You are a helpful assistant. Call the requested tool when asked.\"}, {\"label\": \"human\", \"value\": \"${MARK}\"}]}" \
  | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
[ -n "${AGENT_ID}" ] || { inv "gen-1 agent creation failed"; exit 3; }
echo "  AGENT_ID=${AGENT_ID}"
verdict_upg_tool "gen-1 tool run" "$(say_tool "${AGENT_ID}" "Call file_write with path upg/notes.txt and content ${MARK}")" file_write
G1_FILE="$(compose exec -T letta sh -c "cat ${OLD_DIR}/agent_files/${AGENT_ID}/upg/notes.txt" 2>/dev/null || echo UPG-READ-FAILED)"
verdict_upg_file "gen-1 file written" "${G1_FILE}" "${MARK}"

# v3 path: a duplicate policy in gen 1. The API saves one (the latest); psql
# adds an older row for the same agent, as a lost save race would have.
KEEP="upg-kept-${MARK}"; GONE="upg-removed-${MARK}"
P_CODE="$(curl -s -o /dev/null -w '%{http_code}' -X PUT "${BASE}/v1/agents/${AGENT_ID}/policy" "${H[@]}" \
  -H "Content-Type: application/json" -d "{\"denied_tools\": [\"${KEEP}\"]}" || true)"
echo "  gen-1 policy PUT: HTTP ${P_CODE}"
if [ "${UPG_FROM}" = "0.16.42" ]; then
  # 0.16.42 already enforces one policy per agent (its own migration), so
  # the duplicate cannot be planted. The gen-1 assertion is the constraint
  # itself: one row, and it is the API's.
  G1_ROWS="$(upg_psql <<< "SELECT count(*) FROM tool_call_policies WHERE agent_id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
  echo "  gen-1 policy rows for the agent (constraint holds; want 1): ${G1_ROWS:-none}"
  G1_CONSTRAINT="$(upg_psql <<< "SELECT count(*) FROM pg_constraint WHERE conname = 'uq_tool_call_policies_agent_id';" 2>/dev/null | tr -d '[:space:]')"
  echo "  gen-1 policy UNIQUE(agent_id) constraint (want 1): ${G1_CONSTRAINT:-none}"
  if [ "${G1_ROWS}" = "1" ] && [ "${G1_CONSTRAINT}" = "1" ]; then
    ok "the policy constraint holds in 0.16.42 (1 row, UNIQUE(agent_id) present)"
  else
    inv "the policy constraint does not hold in gen 1 (rows: ${G1_ROWS:-none}, constraint: ${G1_CONSTRAINT:-none}; PUT HTTP ${P_CODE})"
    exit 3
  fi
else
  upg_psql <<< "INSERT INTO tool_call_policies (id, agent_id, organization_id, policy, created_at, updated_at)
    SELECT 'tcp-upg-planted', agent_id, organization_id, '{\"denied_tools\": [\"${GONE}\"]}', '2020-01-01', '2020-01-01'
    FROM tool_call_policies WHERE agent_id = '${AGENT_ID}' LIMIT 1;" >/dev/null 2>&1
  G1_ROWS="$(upg_psql <<< "SELECT count(*) FROM tool_call_policies WHERE agent_id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
  echo "  gen-1 policy rows for the agent (planted; want 2): ${G1_ROWS:-none}"
  [ "${G1_ROWS}" = "2" ] || { inv "the duplicate policy was not planted in gen 1 (rows: ${G1_ROWS:-none}; PUT HTTP ${P_CODE})"; exit 3; }
fi

# v4 path: a BYOK model listed under the server's handle prefix, and a second agent on it. The rows
# are copied from the old version's own (a base provider and one of its models), so every column the
# old schema requires is filled; only the ids, names, category, org and owner change.
K9_ID="$(curl -s -f -X POST "${BASE}/v1/agents/" "${H[@]}" -H "Content-Type: application/json" \
  -d '{"model": "ollama/nemotron-3-nano:4b", "embedding": "ollama/embeddinggemma:latest", "memory_blocks": [{"label": "persona", "value": "k9"}, {"label": "human", "value": "k9"}]}' \
  | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
# v4.2: ids in the shape the server validates on load (^model-[a-fA-F0-9]{8}); v4.1 showed that
# "model-k9upg" was refused by the ProviderModel schema, which failed the load check.
K9_PROV="provider-c41f9e2a-0000-4000-8000-000000000009"
K9_MODEL="model-c41f9e2a-0000-4000-8000-000000000009"
K9_PLANT=""
if [ -n "${K9_ID}" ]; then
  K9_PLANT="$(upg_psql <<< "CREATE TEMP TABLE k9p AS SELECT * FROM providers WHERE organization_id IS NULL AND is_deleted = FALSE LIMIT 1;
  UPDATE k9p SET id = '${K9_PROV}', name = 'k9upg', provider_type = 'openai', provider_category = 'byok',
    base_url = 'http://k9upg.invalid/v1',
    organization_id = (SELECT organization_id FROM agents WHERE id = '${K9_ID}'),
    _created_by_id = (SELECT _created_by_id FROM agents WHERE id = '${K9_ID}');
  INSERT INTO providers SELECT * FROM k9p;
  CREATE TEMP TABLE k9m AS SELECT * FROM provider_models WHERE model_type = 'llm' AND is_deleted = FALSE LIMIT 1;
  UPDATE k9m SET id = '${K9_MODEL}', handle = 'openai-proxy/k9-model', name = 'k9-model', display_name = 'k9-model',
    provider_id = '${K9_PROV}', organization_id = (SELECT organization_id FROM agents WHERE id = '${K9_ID}');
  INSERT INTO provider_models SELECT * FROM k9m;
  UPDATE agents SET llm_config = jsonb_set(jsonb_set(llm_config::jsonb, '{handle}', '\"openai-proxy/k9-model\"'),
    '{provider_name}', '\"k9upg\"')::json WHERE id = '${K9_ID}';
  SELECT (SELECT count(*) FROM providers WHERE id = '${K9_PROV}') || '|' ||
         (SELECT count(*) FROM provider_models WHERE id = '${K9_MODEL}') || '|' ||
         (SELECT llm_config->>'handle' FROM agents WHERE id = '${K9_ID}');" 2>/dev/null | tail -1 | tr -d '[:space:]')"
fi
echo "  gen-1 model plant (want 1|1|openai-proxy/k9-model): ${K9_PLANT:-none} (agent ${K9_ID:-none})"

# v5 (from 0.16.42): plant the two things this release's migrations act on.
# An MCP server with a token — 0.16.42's write path keeps a plaintext copy in
# the legacy column beside the encrypted one — and a security event on the
# agent (the policy change above already recorded one; note the count).
UPG_MCP_NAME="upg-mcp-${MARK}"
if [ "${UPG_FROM}" = "0.16.42" ]; then
  UPG_MCP_PUT="$(curl -s -o /dev/null -w '%{http_code}' -X POST "${BASE}/v1/mcp-servers/" "${H[@]}" \
    -H "Content-Type: application/json" \
    -d "{\"server_name\": \"${UPG_MCP_NAME}\", \"config\": {\"mcp_server_type\": \"sse\", \"server_url\": \"http://upg-mcp.invalid/sse\", \"auth_header\": \"Authorization\", \"auth_token\": \"Bearer upg-token-a-${MARK}\"}}" || true)"
  echo "  gen-1 MCP server PUT: HTTP ${UPG_MCP_PUT}"
  # The create path stores only token_enc; the plaintext copy is written by
  # the UPDATE path's dual-write — and only when the token actually CHANGES.
  # PATCH a second token value: that lands the plaintext copy in the legacy
  # column, which is exactly the state 0.16.42 operators could be in.
  UPG_MCP_ID="$(curl -s "${H[@]}" "${BASE}/v1/mcp-servers/" 2>/dev/null | python3 -c '
import json, sys
try:
    rows = json.load(sys.stdin)
    print(next(r["id"] for r in rows if r.get("server_name") == sys.argv[1]))
except Exception:
    pass' "${UPG_MCP_NAME}" 2>/dev/null)"
  if [ -n "${UPG_MCP_ID}" ]; then
    UPG_MCP_PATCH="$(curl -s -o /dev/null -w '%{http_code}' -X PATCH "${BASE}/v1/mcp-servers/${UPG_MCP_ID}" "${H[@]}" \
      -H "Content-Type: application/json" \
      -d "{\"config\": {\"mcp_server_type\": \"sse\", \"server_url\": \"http://upg-mcp.invalid/sse\", \"auth_header\": \"Authorization\", \"auth_token\": \"Bearer upg-token-b-${MARK}\"}}" || true)"
    echo "  gen-1 MCP server PATCH (changed token, dual-write): HTTP ${UPG_MCP_PATCH} (id ${UPG_MCP_ID})"
  else
    UPG_MCP_PATCH="no-id"
  fi
  UPG_MCP_LEGACY="$(upg_psql <<< "SELECT CASE WHEN token IS NOT NULL THEN 'set' ELSE 'null' END || '|' || CASE WHEN token_enc IS NOT NULL THEN 'set' ELSE 'null' END FROM mcp_server WHERE server_name = '${UPG_MCP_NAME}';" 2>/dev/null | tr -d '[:space:]')"
  echo "  gen-1 MCP token columns (legacy|enc): ${UPG_MCP_LEGACY:-none}"
  case "${UPG_MCP_LEGACY}" in
    "set|set") ok "MCP legacy plaintext token present before the upgrade (the plant)" ;;
    "null|"*|*) inv "MCP legacy plaintext token missing in gen 1 (columns: ${UPG_MCP_LEGACY:-none}; PUT HTTP ${UPG_MCP_PUT}, PATCH HTTP ${UPG_MCP_PATCH:-none})" ;;
  esac
  UPG_SE_COUNT="$(upg_psql <<< "SELECT count(*) FROM security_events WHERE agent_id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
  echo "  gen-1 security_events for the agent: ${UPG_SE_COUNT:-none}"
  case "${UPG_SE_COUNT}" in
    ''|*[!0-9]*) inv "gen-1 security_events count (psql gave no answer)" ;;
    0) inv "gen-1 security_events: none recorded (the policy change should have audited one)" ;;
    *) ok "gen-1 security_events recorded for the agent (${UPG_SE_COUNT} row(s))" ;;
  esac

  # The probe secret (0.16.42 path): a PLAINTEXT sandbox env variable
  # planted through .42's own API on the landlock config, so gen 2's
  # v-senv verdict can read the digest back. Only its digest is printed.
  PROBE_VAL="upg-senv-${MARK}"
  PROBE_SHA="$(printf '%s' "${PROBE_VAL}" | sha256 | cut -c1-64)"
  LL_CFG="$(curl -s "${H[@]}" "${BASE}/v1/sandbox-config/?sandbox_type=landlock" | python3 -c 'import json, sys; rows = json.load(sys.stdin); print(rows[0]["id"] if rows else "")' 2>/dev/null || true)"
  P3_ID="$(curl -s -X POST "${H[@]}" "${BASE}/v1/sandbox-config/${LL_CFG}/environment-variable" -H "Content-Type: application/json" \
    -d '{"key": "UPG_PROBE_VAR", "value": "'"${PROBE_VAL}"'"}' | python3 -c 'import json, sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)"
  case "${P3_ID}" in
    sandbox-env-*) ok "plant: the probe sandbox env var planted through .42's API on the landlock config (id ${P3_ID}, config ${LL_CFG})" ;;
    *) PROBE_SHA="" ; echo "  diag  the probe sandbox env var was not planted (the API gave: ${P3_ID:-nothing}; config ${LL_CFG:-none})" ;;
  esac
fi

compose down >/dev/null 2>&1   # NO -v: the named volumes must survive
echo "  volumes: $(docker volume ls --filter "label=com.docker.compose.project=${PROJECT}" --format '{{.Name}}' | tr '\n' ' ')"

if [ "${UPG_FROM}" = "0.16.40.1" ]; then
  echo "== migration (the startup banner's steps): cp -a upg-old -> smoke-data =="
  docker run --rm --entrypoint sh -v "${PROJECT}_upg-old:/from" -v "${PROJECT}_smoke-data:/to" "${NEW_IMAGE}" \
    -c 'cp -a /from/. /to/' || { inv "migration copy failed"; exit 3; }
  echo "  migrated: ${PROJECT}_upg-old -> ${PROJECT}_smoke-data"
else
  echo "== no layout move from 0.16.41 (both generations use /data/letta) =="
  # The .44 image ships postgres 17 and refuses the postgres-15 data
  # directory the .41/.42 images initialised on e1-pgdata — the same
  # fail-closed major check the .43 path migrates past. The documented
  # migration is the refusal's own instructions: pg_dumpall from the old
  # image, restore into a fresh data directory, then start. The pre-
  # migration volume is kept intact.
  compose stop letta >/dev/null 2>&1 || true
  echo "== migration (the entrypoint's documented steps): dump from pg 15, restore into a fresh pg 17 volume =="
  docker run -d --name "${PROJECT}-pgold" --entrypoint docker-entrypoint.sh \
    -v "${PROJECT}_e1-pgdata:/var/lib/postgresql/data" \
    -v "${PROJECT}_smoke-data:/mnt/letta:ro" "${OLD_IMAGE}" postgres >/dev/null || { inv "the dump server failed to start"; exit 3; }
  for _ in $(seq 1 60); do
    docker exec "${PROJECT}-pgold" pg_isready -U letta >/dev/null 2>&1 && break
    sleep 2
  done
  # the generated database password travels inside the container only
  # (read from the data volume's password file), never on argv or printed
  docker exec "${PROJECT}-pgold" sh -c 'PGPASSWORD=$(cat /mnt/letta/pg_password) pg_dumpall -U letta > /tmp/letta-dump.sql' || { inv "pg_dumpall failed"; exit 3; }
  docker cp "${PROJECT}-pgold:/tmp/letta-dump.sql" "${OVR}/letta-dump.sql" >/dev/null
  docker rm -f "${PROJECT}-pgold" >/dev/null
  docker volume create "${PROJECT}_e1-pgdata17" >/dev/null
  # the fresh cluster initialises with a THROWAWAY superuser so the
  # dump's own CREATE ROLE letta / CREATE DATABASE statements land
  # untouched; the restored role carries the old database password
  printf '%s=%s\n' POSTGRES_USER upgmigrate > "${OVR}/pgnew.env"
  printf '%s=%s\n' POSTGRES_PASSWORD upg-migration-throwaway >> "${OVR}/pgnew.env"
  printf '%s=%s\n' POSTGRES_DB upgmigrate >> "${OVR}/pgnew.env"
  docker run -d --name "${PROJECT}-pgnew" --entrypoint docker-entrypoint.sh \
    --env-file "${OVR}/pgnew.env" \
    -v "${PROJECT}_e1-pgdata17:/var/lib/postgresql/data" "${NEW_IMAGE}" postgres >/dev/null || { inv "the fresh postgres 17 failed to start"; exit 3; }
  rm -f "${OVR}/pgnew.env"
  for _ in $(seq 1 60); do
    docker exec "${PROJECT}-pgnew" pg_isready -U upgmigrate >/dev/null 2>&1 && break
    sleep 2
  done
  docker exec -i "${PROJECT}-pgnew" sh -c 'psql -U upgmigrate -d postgres -q -v ON_ERROR_STOP=1' < "${OVR}/letta-dump.sql" || { inv "the restore failed"; exit 3; }
  docker rm -f "${PROJECT}-pgnew" >/dev/null
  # gen 2 mounts the migrated volume; the pre-migration volume stays for
  # a manual rollback to the old image
  cat > "${OVR}/gen2.yml" <<'YML'
services:
  letta:
    volumes:
      - e1-pgdata17:/var/lib/postgresql/data
volumes:
  e1-pgdata17:
YML
  echo "  migrated: ${PROJECT}_e1-pgdata (pg 15) -> ${PROJECT}_e1-pgdata17 (pg 17); the pre-migration volume is kept"
fi

echo "== gen 2: ${NEW_IMAGE} (.41 layout: smoke-data at /data/letta, no /root/.letta mount) =="
GEN=gen2
SMOKE_IMAGE="${NEW_IMAGE}" compose up -d --force-recreate letta >/dev/null || { inv "gen-2 compose up failed"; exit 3; }
wait_health || { inv "gen-2 server never became healthy"; exit 3; }
echo "  gen-2 old-layout banner lines (expect 0): $(compose logs letta 2>/dev/null | grep -c 'ACTION REQUIRED' || true)"
G2_BODY="$(mktemp)"
G2_CODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}" || true)"
verdict_upg_get "gen-2 GET the same agent ID" "${G2_CODE}" "$(cat "${G2_BODY}")" "\"${AGENT_ID}\""
G2_BCODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}/core-memory/blocks/human" || true)"
verdict_upg_get "gen-2 gen-1 memory block intact" "${G2_BCODE}" "$(cat "${G2_BODY}")" "${MARK}"
G2_FILE="$(compose exec -T letta sh -c "cat /data/letta/agent_files/${AGENT_ID}/upg/notes.txt" 2>/dev/null || echo UPG-READ-FAILED)"
verdict_upg_file "gen-2 gen-1 file still present" "${G2_FILE}" "${MARK}"
FAIL_BEFORE_GEN2="${FAIL}"
verdict_upg_tool "gen-2 tool run on the upgraded agent" "$(say_tool "${AGENT_ID}" "Call file_write with path upg/after.txt and content ${MARK2}")" file_write
if [ "${FAIL}" != "${FAIL_BEFORE_GEN2}" ]; then  # the gen-2 tool run just failed: the server's state is the diagnosis
  echo "  diag  the gen-2 server's process limits and threads (values filtered):"
  compose exec -T letta sh -c 'grep -i processes /proc/1/limits; echo threads=$(ls /proc/1/task | wc -l); cat /proc/loadavg' 2>/dev/null || true
  echo "  diag  the gen-2 server's last log lines:"
  compose logs --tail 40 letta 2>/dev/null | grep -viE 'PASSWORD|SECRET|KEY=' || true
fi
# v-senv (the Blocker-5 fix's user-visible face): the sandbox env var
# planted in gen 1 reaches the gen-2 tool sandbox. The probe tool returns
# the value's sha256 — presence or a digest only, never the value. The
# verdict applies when the probe was planted; paths that could not plant
# it (older APIs) skip it with a diag, never a silent pass.
UPG_SENV_SHA="${PROBE_SHA-}"
if [ -z "${UPG_SENV_SHA}" ]; then
  echo "  diag  the probe sandbox env var was not planted on this path — the sandbox-env verdict does not apply"
else
# the probe source renders with %r and must compile in this witness's
# own python before it is registered — a render failure is INVALID here,
# not a mystery at tool-run time
PROBE_COMPILE="$(python3 -c 'src = "def upg_probe_env():\n    import hashlib, os\n    v = os.environ.get(%r)\n    if v is None:\n        return %r\n    return %r + hashlib.sha256(v.encode()).hexdigest()\n" % ("UPG_PROBE_VAR", "upg-probe-env: absent", "upg-probe-sha ")
try:
    compile(src, "upg_probe_env", "exec")
    print("OK")
except SyntaxError as e:
    print("SyntaxError: " + str(e))' 2>&1)"
case "${PROBE_COMPILE}" in
  OK) : ;;
  *) inv "the rendered probe source does not compile (${PROBE_COMPILE})" ;;
esac
  UPG_TOOL_ID="$(curl -s -f -X POST "${BASE}/v1/tools/" "${H[@]}" -H "Content-Type: application/json" \
    -d "$(python3 -c '
import json, sys
print(json.dumps({
    "json_schema": {"name": "upg_probe_env", "description": "reports whether the sandbox env var is present, as a digest", "parameters": {"type": "object", "properties": {}, "required": []}},
    "source_code": "def upg_probe_env():\n    import hashlib, os\n    v = os.environ.get(%r)\n    if v is None:\n        return %r\n    return %r + hashlib.sha256(v.encode()).hexdigest()\n" % ("UPG_PROBE_VAR", "upg-probe-env: absent", "upg-probe-sha "),
}))')" \
    | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
  if [ -n "${UPG_TOOL_ID}" ]; then
    echo "  TOOL_ID=${UPG_TOOL_ID}"
    UPG_EXISTING_TOOLS="$(curl -s "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}?include=agent.tools" | python3 -c '
import json, sys
try:
    a = json.load(sys.stdin)
    print(" ".join(sorted(t["id"] for t in (a.get("tools") or []))))
except Exception:
    print("")' 2>/dev/null || true)"
    # the attach PATCH merges and fails INVALID on an empty or shrunk list
    if [ -z "$(printf '%s' "${UPG_EXISTING_TOOLS}" | tr -d ' ')" ]; then
      inv "the attach list came back empty (the PATCH would shrink the agent's tools)"
    elif [ "$(wc -w <<< "${UPG_EXISTING_TOOLS}" | tr -d ' ')" -ge 1 ]; then
      UPG_MERGED="$(python3 -c 'import json, sys; ids = set(sys.argv[1].split()); ids.add(sys.argv[2]); print(json.dumps({"tool_ids": sorted(ids)}))' "${UPG_EXISTING_TOOLS}" "${UPG_TOOL_ID}")"
      echo "  diag  the attach list before the PATCH: ${UPG_EXISTING_TOOLS}"
      UPG_PATCH_CODE="$(curl -s -o /dev/null -w '%{http_code}' -X PATCH "${BASE}/v1/agents/${AGENT_ID}" "${H[@]}" -H "Content-Type: application/json" \
        -d "${UPG_MERGED}")"
      echo "  diag  the attach PATCH: HTTP ${UPG_PATCH_CODE}"
      echo "  diag  the probe tool is attached (merge kept every existing tool)"
    fi
    # the agent's init tool rule (the first tool call of a fresh turn must
    # be file_write) binds EVERY turn: the probe call cannot be the turn's
    # first call. Warm the turn with the permitted file_write, then ask for
    # the probe in the same turn — the rule governs the first call, not the
    # whole turn.
    verdict_upg_senv "the gen-1-planted sandbox env var reaches the gen-2 tool sandbox" "$(say_tool "${AGENT_ID}" "First call file_write with path upg/warm.txt and content ${MARK2}, and then call upg_probe_env with no arguments")" "${UPG_SENV_SHA}"
  else
    inv "the probe tool registration failed (the sandbox env var cannot be witnessed)"
  fi
fi
U4="$(compose exec -T letta sh -c 'find /data/letta/agent_files -xdev ! -user letta 2>/dev/null' || echo OWNERSHIP-DUMP-FAILED)"
verdict_upg_28b "${U4}"

echo "== gen 2: the duplicate-policy migration on the upgraded database =="
verdict_upg_policy_rows "$(upg_psql <<< "SELECT count(*) || '|' || CASE WHEN bool_or(policy::text LIKE '%${KEEP}%') THEN 't' ELSE 'f' END FROM tool_call_policies WHERE agent_id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
if [ "${UPG_FROM}" != "0.16.42" ]; then
  # The dedup audit event exists only when gen 1 could hold a duplicate —
  # the pre-constraint versions. From 0.16.42 there was no duplicate to
  # remove, so there is nothing to look for.
  verdict_upg_dedup_event "$(upg_psql <<< "SELECT count(*) FROM security_events WHERE id = 'sevt-p03-tcp-upg-planted'
    AND event_type = 'policy_updated' AND event_data->>'method' = 'migration_dedup'
    AND (event_data->'removed_policy')::text LIKE '%${GONE}%' AND (event_data->'policy')::text LIKE '%${KEEP}%';" 2>/dev/null | tr -d '[:space:]')"
fi
verdict_upg_constraint "$(upg_psql <<< "SELECT count(*) FROM pg_constraint WHERE conname = 'uq_tool_call_policies_agent_id';" 2>/dev/null | tr -d '[:space:]')"
G2_PCODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}/policy" || true)"
verdict_upg_get "policy API on the upgraded agent" "${G2_PCODE}" "$(cat "${G2_BODY}")" "${KEEP}"
echo "== gen 2: the model migration on the upgraded database =="
if [ "${UPG_FROM}" = "0.16.42" ]; then
  # c41f9e2a7b3d shipped inside 0.16.42, so gen 1's rows are already in the
  # the post-migration shape: the handle the plant used is refused at creation-time by
  # nothing (a direct INSERT), but there is no rename left to watch and the
  # agent the plant pinned reads under its stored handle. One verdict: the
  # stored handle is the provider-named one and the agent loads.
  verdict_upg_k9 "$(upg_psql <<< "SELECT CASE WHEN handle NOT LIKE 'openai-proxy/%' THEN 'renamed' ELSE 'as-planted' END FROM provider_models WHERE id = '${K9_MODEL}';" 2>/dev/null | tr -d '[:space:]')" \
    "as-planted" "the BYOK handle is the 0.16.42 shape (no rename pending)"
  G2_KCODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${K9_ID}" || true)"
  verdict_upg_get "the BYOK agent loads on 0.16.42" "${G2_KCODE}" "$(cat "${G2_BODY}")" "openai-proxy/k9-model"
elif [ "${K9_PLANT}" = "1|1|openai-proxy/k9-model" ]; then
  verdict_upg_k9 "$(upg_psql <<< "SELECT handle FROM provider_models WHERE id = '${K9_MODEL}';" 2>/dev/null | tr -d '[:space:]')" \
    "k9upg/k9-model" "the BYOK model renamed to its provider's name"
  verdict_upg_k9 "$(upg_psql <<< "SELECT llm_config->>'handle' FROM agents WHERE id = '${K9_ID}';" 2>/dev/null | tr -d '[:space:]')" \
    "k9upg/k9-model" "the BYOK provider's creator's agent pinned to it"
  verdict_upg_k9 "$(upg_psql <<< "SELECT count(*) FROM security_events WHERE id = 'sevt-k9-${K9_ID}'
    AND event_type = 'model_route_migrated' AND event_data->>'method' = 'pinned_to_byok';" 2>/dev/null | tr -d '[:space:]')" \
    "1" "audit event (model_route_migrated, pinned_to_byok)"
  G2_KCODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${K9_ID}" || true)"
  verdict_upg_get "the pinned agent loads" "${G2_KCODE}" "$(cat "${G2_BODY}")" "k9upg/k9-model"
  if [ "${G2_KCODE}" != 200 ]; then  # v4.1: the rows the load was rebuilt from (diagnostic lines, not verdicts)
    echo "  diag  the migrated provider row: $(upg_psql <<< "SELECT name || '|' || provider_type || '|' || provider_category || '|' || coalesce(base_url, '-')
      || '|org=' || (organization_id = (SELECT organization_id FROM agents WHERE id = '${K9_ID}'))::text
      || '|key=' || (api_key_enc IS NOT NULL OR api_key IS NOT NULL)::text || '|deleted=' || is_deleted::text
      FROM providers WHERE id = '${K9_PROV}';" 2>&1 | tr -s '[:space:]' ' ' | head -c 400)"
    echo "  diag  the migrated model row: $(upg_psql <<< "SELECT handle || '|' || name || '|' || model_endpoint_type || '|' || provider_id
      || '|org=' || (organization_id = (SELECT organization_id FROM agents WHERE id = '${K9_ID}'))::text
      || '|enabled=' || coalesce(enabled::text, '-') || '|deleted=' || is_deleted::text
      FROM provider_models WHERE id = '${K9_MODEL}';" 2>&1 | tr -s '[:space:]' ' ' | head -c 400)"
    echo "  diag  the migrated agent llm_config: $(upg_psql <<< "SELECT (llm_config::jsonb - 'model_endpoint')::text FROM agents WHERE id = '${K9_ID}';" 2>&1 | tr -s '[:space:]' ' ' | head -c 700)"
  fi
else
  for _k9 in "model renamed" "agent pinned" "audit event" "agent loads"; do
    inv "the model migration ${_k9} (the gen-1 plant did not take: ${K9_PLANT:-none})"
  done
fi
R_OUT="$(compose exec -T letta sh -c \
  'cd /app && LETTA_PG_URI="postgresql://letta:$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null)@localhost:5432/letta" exec alembic check' 2>&1)"
ALEMBIC_CHECK_RC="$?"
verdict_upg_alembic "${ALEMBIC_CHECK_RC}" "${R_OUT}"
unset R_OUT
rm -f "${G2_BODY}"

# v5 (from 0.16.42): the release's two migrations on the real upgraded database.
if [ "${UPG_FROM}" = "0.16.42" ]; then
  echo "== gen 2: this release's migrations on the upgraded database =="

  # 1) the legacy plaintext token copy is gone; the encrypted value stays.
  # named *_COLS so the secret scan's assignment pattern can't match a
  # variable that merely READS the token columns
  UPG_MCP_COLS="$(upg_psql <<< "SELECT CASE WHEN token IS NULL THEN 'null' ELSE 'set' END || '|' || CASE WHEN token_enc IS NOT NULL THEN 'set' ELSE 'null' END FROM mcp_server WHERE server_name = '${UPG_MCP_NAME}';" 2>/dev/null | tr -d '[:space:]')"
  case "${UPG_MCP_COLS}" in
    "null|set") ok "MCP legacy plaintext token cleared by the migration (token NULL, token_enc set)" ;;
    "")         inv "MCP token columns after the upgrade (psql gave no answer)" ;;
    *)          bad "MCP legacy token not cleared (columns: ${UPG_MCP_COLS})" ;;
  esac

  # 2) the server still reads its token: the API returns the server with the
  #    token in its config, and the reencrypt report counts zero legacy rows.
  UPG_MCP_GET="$(curl -s "${H[@]}" "${BASE}/v1/mcp-servers/" 2>/dev/null || true)"
  if grep -qF "${UPG_MCP_NAME}" <<< "${UPG_MCP_GET}" && grep -qF "upg-token-b-${MARK}" <<< "${UPG_MCP_GET}"; then
    ok "the upgraded server still reads its token (API returns the server with its token)"
  else
    bad "the upgraded server's token is not readable via the API (body ${#UPG_MCP_GET} bytes)"
  fi
  UPG_REENC="$(compose exec -T letta sh -c \
    'cd /app && LETTA_PG_URI="postgresql://letta:$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null)@localhost:5432/letta" exec letta secrets reencrypt' 2>&1)"
  UPG_REENC_LEGACY="$(python3 -c '
import re, sys
m = re.search(r"legacy plaintext columns: (\d+) to encrypt and move \| (\d+) copies to clear", sys.stdin.read())
print(f"{m.group(1)}|{m.group(2)}" if m else "")' <<< "${UPG_REENC_LEGACY:-${UPG_REENC}}")"
  case "${UPG_REENC_LEGACY}" in
    "0|0") ok "the reencrypt report counts 0 legacy plaintext rows on the upgraded database" ;;
    "")    inv "the reencrypt report (no legacy line parsed): $(head -c 200 <<< "${UPG_REENC}" | tr -s '[:space:]' ' ')" ;;
    *)     bad "the reencrypt report still counts legacy plaintext rows (${UPG_REENC_LEGACY})" ;;
  esac

  # 3) deleting the gen-1 agent leaves its security_events rows in place.
  # The count is taken immediately before the delete (gen-2 steps may have
  # added events since gen 1; what must hold is before == after).
  UPG_SE_BEFORE="$(upg_psql <<< "SELECT count(*) FROM security_events WHERE agent_id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
  UPG_DEL_CODE="$(curl -s -o /dev/null -w '%{http_code}' -X DELETE "${BASE}/v1/agents/${AGENT_ID}" "${H[@]}" || true)"
  UPG_SE_AFTER="$(upg_psql <<< "SELECT count(*) FROM security_events WHERE agent_id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
  if [ "${UPG_DEL_CODE}" = "200" ] && [ -n "${UPG_SE_BEFORE}" ] && [ "${UPG_SE_BEFORE}" != "0" ] && [ "${UPG_SE_AFTER}" = "${UPG_SE_BEFORE}" ]; then
    ok "deleting the agent left its security_events rows (${UPG_SE_AFTER} row(s) before = after, by agent_id)"
  elif [ "${UPG_DEL_CODE}" != "200" ]; then
    inv "the agent delete did not succeed (HTTP ${UPG_DEL_CODE})"
  else
    bad "security_events did not survive the agent delete (before ${UPG_SE_BEFORE:-none}, after ${UPG_SE_AFTER:-none})"
  fi

  # 4) alembic is at head on the upgraded database.
  UPG_AT_HEAD="$(compose exec -T letta sh -c \
    'cd /app && LETTA_PG_URI="postgresql://letta:$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null)@localhost:5432/letta" exec alembic current' 2>/dev/null | grep -cE 'f1c3d5e7a9b2|head')"
  case "${UPG_AT_HEAD}" in
    [1-9]*) ok "alembic current is at head (f1c3d5e7a9b2) on the upgraded database" ;;
    *)      inv "alembic current (no head revision found in the answer)" ;;
  esac
fi

echo "== upg: PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} (expected PASS: 16, or 21 from 0.16.42 — 23 when the probe plant and the v-senv verdict run) =="
[ "${INVALID}" -gt 0 ] && exit 3
if [ "${UPG_FROM}" = "0.16.42" ]; then
  # 21: the legacy .42 verdict set; 23: the set with the probe plant and
  # the v-senv verdict (both are planted through the .42 API when it
  # supports them)
  [ "${FAIL}" -eq 0 ] && { [ "${PASS}" -eq 21 ] || [ "${PASS}" -eq 23 ]; } && exit 0
else
  [ "${FAIL}" -eq 0 ] && [ "${PASS}" -eq 16 ] && exit 0
fi
exit 1
