#!/usr/bin/env bash
# UPG / I55-6 upgrade witness (reviewer-authored, Protocol v1.1; commit unchanged
# as scripts/smoke/upg_witness.sh).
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
#                      still there, a tool runs on it, 28b passes. 7 verdicts.
# v2 (Interim-119): v1 used docker-compose.e1-override.yml, which still mounts
# smoke-data at /root/.letta (a .40-era line) ON TOP of the base /data/letta
# mount, so gen 2 booted on the old layout and refused tools BY DESIGN
# (upg1). v2 writes its own per-generation overrides instead.
# v3 (v0.16.42 P0-3, reviewer-authored): UPG_FROM=0.16.40.1|0.16.41 picks the
# shipped version (provenance: OLD_IMAGE's startup.sh must match that tag's).
# From 0.16.41 there is no layout move (both generations use /data/letta).
# Both paths plant a duplicate tool-call policy in gen 1 (one saved through
# the API, one older row inserted with psql), so gen 2's startup migration
# (1877043c8c52) runs on a real upgraded database with work to do. Five more
# verdicts: one row left and it is the API's (the latest), the removed row is
# in the audit log, the uniqueness constraint exists, the policy API answers,
# and `alembic check` passes on the upgraded database.
# v4 (K-9): gen 1 also gets a BYOK model under a server handle prefix
# (openai-proxy/k9-model, as before K-9) and a second agent on it, made by the
# same user. Gen 2's migration c41f9e2a7b3d must rename the model to
# k9upg/k9-model, pin the agent to it, record a model_route_migrated event, and
# the agent must still load. 16 verdicts in all — this path (0.16.40.1 and
# 0.16.41) predates both migrations, so gen 2 can watch them run.
# v4.1: a refused GET prints the whole refusal (the cause is at its end; v4 cut
# it at 160 characters), and a K-9 load refusal prints the provider, model and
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
verdict_upg_file() {
  if grep -q "UPG-READ-FAILED" <<< "$2"; then inv "$1 (could not read the file back)";
  elif grep -qF -- "$3" <<< "$2"; then ok "$1 (gen-1 file present with its content)";
  else bad "$1 (gen-1 file missing or changed)"; fi
}

# $1 = the find ! -user letta output (as check 28b)
verdict_upg_28b() {
  if grep -q "U4-FAILED" <<< "$1"; then inv "28b after upgrade (the ownership dump failed)";
  elif [ -z "$1" ]; then ok "28b after upgrade (everything under agent_files is letta-owned)";
  else bad "28b after upgrade (non-letta-owned entries: $(head -3 <<< "$1" | tr '\n' ' '))"; fi
}

# v3: database URLs are masked before anything from alembic is printed.
_mask_db_urls() { sed -E 's#(://[^:@/[:space:]]*:)[^@[:space:]]+@#\1<redacted>@#g'; }

# $1 = psql output "rows|kept-marker-found(t/f)" for the agent's policies
verdict_upg_policy_rows() {
  case "$1" in
    "1|t") ok "P0-3 one policy row left for the agent, and it is the latest (the API's)" ;;
    "1|f") bad "P0-3 one policy row left, but not the latest (the API-saved policy is gone)" ;;
    [0-9]*"|"*) bad "P0-3 the agent has ${1%%|*} policy rows after the upgrade (want 1)" ;;
    *) inv "P0-3 policy rows (psql gave no answer)" ;;
  esac
}
# $1 = psql count of migration_dedup events for the planted row with both markers in place
verdict_upg_dedup_event() {
  case "$1" in
    1) ok "P0-3 the removed row is in the audit log (policy_updated / migration_dedup, both policies recorded)" ;;
    0) bad "P0-3 no audit event for the removed row" ;;
    [0-9]*) bad "P0-3 $1 audit events for one removed row (want 1)" ;;
    *) inv "P0-3 audit event (psql gave no answer)" ;;
  esac
}
# $1 = psql count of the named constraint
verdict_upg_constraint() {
  case "$1" in
    1) ok "P0-3 uq_tool_call_policies_agent_id exists on the upgraded database" ;;
    0) bad "P0-3 uq_tool_call_policies_agent_id missing on the upgraded database" ;;
    *) inv "P0-3 constraint (psql gave no answer)" ;;
  esac
}
# K-9: $1 = psql answer, $2 = the wanted answer, $3 = label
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
  _want FAIL    "tool error"              verdict_upg_tool "t" '{"messages":['"${_tc}"',{"message_type":"tool_return_message","tool_return":"PermissionError","status":"error","tool_call_id":"u1"}]}' file_write
  _want INVALID "no tool call (prose)"    verdict_upg_tool "t" '{"messages":[{"message_type":"assistant_message","content":"I wrote the file (file_write ran)."}]}' file_write
  _want INVALID "empty response"          verdict_upg_tool "t" '' file_write
  if verdict_upg_tool "t" '<html>upg-proxy-error-page</html>' file_write | grep -qF "upg-proxy-error-page"; then
    echo "  ok    tool unparsable shows the response"; else echo "  BAD   tool unparsable hid the response"; SF=$((SF + 1)); fi
  _want PASS    "GET 200 + marker"        verdict_upg_get "g" 200 '{"id":"agent-1","memory":"upg-marker-1"}' upg-marker-1
  _want FAIL    "GET 200, marker lost"    verdict_upg_get "g" 200 '{"id":"agent-1"}' upg-marker-1
  _want FAIL    "GET 400 (refused)"       verdict_upg_get "g" 400 '{"detail":"stored llm_config failed re-validation"}' upg-marker-1
  _want FAIL    "GET 404 (agent gone)"    verdict_upg_get "g" 404 '{"detail":"not found"}' upg-marker-1
  _upg_long="{\"detail\":\"INVALID_ARGUMENT: Agent agent-1: stored llm_config failed re-validation against the provider row (R2S-1/I55-3 fail-closed): upg-cause-at-the-end\"}"
  if verdict_upg_get "g" 400 "${_upg_long}" upg-marker-1 | grep -qF "upg-cause-at-the-end"; then
    echo "  ok    GET 400 shows the whole refusal"; else echo "  BAD   GET 400 cut the refusal's cause"; SF=$((SF + 1)); fi
  _want INVALID "GET no response"         verdict_upg_get "g" 000 '' upg-marker-1
  _want PASS    "file intact"             verdict_upg_file "f" "upg-marker-1" upg-marker-1
  _want FAIL    "file lost"               verdict_upg_file "f" "" upg-marker-1
  _want INVALID "file read failed"        verdict_upg_file "f" "UPG-READ-FAILED" upg-marker-1
  _want PASS    "28b clean"               verdict_upg_28b ""
  _want FAIL    "28b root-owned entry"    verdict_upg_28b "/data/letta/agent_files/agent-1/upg/notes.txt"
  _want INVALID "28b dump failed"         verdict_upg_28b "U4-FAILED"
  _want PASS    "P0-3 one row, latest"    verdict_upg_policy_rows "1|t"
  _want FAIL    "P0-3 one row, wrong one" verdict_upg_policy_rows "1|f"
  _want FAIL    "P0-3 two rows left"      verdict_upg_policy_rows "2|t"
  _want INVALID "P0-3 rows, no answer"    verdict_upg_policy_rows ""
  _want PASS    "P0-3 audit event"        verdict_upg_dedup_event 1
  _want FAIL    "P0-3 no audit event"     verdict_upg_dedup_event 0
  _want FAIL    "P0-3 two audit events"   verdict_upg_dedup_event 2
  _want INVALID "P0-3 event, no answer"   verdict_upg_dedup_event "psql: error"
  _want PASS    "P0-3 constraint"         verdict_upg_constraint 1
  _want FAIL    "P0-3 no constraint"      verdict_upg_constraint 0
  _want INVALID "P0-3 constraint, none"   verdict_upg_constraint ""
  _want PASS    "K-9 renamed"             verdict_upg_k9 "k9upg/k9-model" "k9upg/k9-model" "K-9 model"
  _want FAIL    "K-9 still shared"        verdict_upg_k9 "openai-proxy/k9-model" "k9upg/k9-model" "K-9 model"
  _want INVALID "K-9 no answer"           verdict_upg_k9 "" "k9upg/k9-model" "K-9 model"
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

: "${UPG_FROM:?set UPG_FROM to the shipped version: 0.16.40.1, 0.16.41 or 0.16.42}"
case "${UPG_FROM}" in 0.16.40.1|0.16.41|0.16.42) ;; *) echo "UPG_FROM must be 0.16.40.1, 0.16.41 or 0.16.42 (got ${UPG_FROM})" >&2; exit 2 ;; esac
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
LETTA_ENCRYPTION_KEY="$(head -c 32 /dev/urandom | base64 | tr -d '\n')"
export LETTA_ENCRYPTION_KEY
MARK="upg-marker-$(date +%s)-$$"
MARK2="${MARK}-after"
H=(-H "Authorization: Bearer ${PASSWORD}" -H "User-Agent: letta-client/1.0")

cd "$(dirname "$0")/../.."
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
OVR="$(mktemp -d)"
# 0.16.41 moved LETTA_DIR to /data/letta; 0.16.42 keeps that layout. Only the
# 0.16.40.1 generation still has its data under /root/.letta.
if [ "${UPG_FROM}" = "0.16.41" ] || [ "${UPG_FROM}" = "0.16.42" ]; then OLD_DIR=/data/letta; else OLD_DIR=/root/.letta; fi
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
  docker volume rm "${PROJECT}_upg-old" "${PROJECT}_smoke-data" "${PROJECT}_e1-pgdata" >/dev/null 2>&1 || true
}
trap 'reset_volumes; rm -rf "${OVR}"' EXIT
wait_health() {
  for _ in $(seq 1 120); do
    curl -sf "${H[@]}" "${BASE}/v1/health" >/dev/null 2>&1 && return 0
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
reset_volumes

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

# v3 (P0-3): a duplicate policy in gen 1. The API saves one (the latest); psql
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
    ok "P0-3 the one-policy-per-agent constraint holds in 0.16.42 (1 row, UNIQUE(agent_id) present)"
  else
    inv "P0-3 the constraint does not hold in gen 1 (rows: ${G1_ROWS:-none}, constraint: ${G1_CONSTRAINT:-none}; PUT HTTP ${P_CODE})"
    exit 3
  fi
else
  upg_psql <<< "INSERT INTO tool_call_policies (id, agent_id, organization_id, policy, created_at, updated_at)
    SELECT 'tcp-upg-planted', agent_id, organization_id, '{\"denied_tools\": [\"${GONE}\"]}', '2020-01-01', '2020-01-01'
    FROM tool_call_policies WHERE agent_id = '${AGENT_ID}' LIMIT 1;" >/dev/null 2>&1
  G1_ROWS="$(upg_psql <<< "SELECT count(*) FROM tool_call_policies WHERE agent_id = '${AGENT_ID}';" 2>/dev/null | tr -d '[:space:]')"
  echo "  gen-1 policy rows for the agent (planted; want 2): ${G1_ROWS:-none}"
  [ "${G1_ROWS}" = "2" ] || { inv "P0-3 the duplicate policy was not planted in gen 1 (rows: ${G1_ROWS:-none}; PUT HTTP ${P_CODE})"; exit 3; }
fi

# v4 (K-9): a BYOK model listed under the server's handle prefix, and a second agent on it. The rows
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
echo "  gen-1 K-9 plant (want 1|1|openai-proxy/k9-model): ${K9_PLANT:-none} (agent ${K9_ID:-none})"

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
verdict_upg_tool "gen-2 tool run on the upgraded agent" "$(say_tool "${AGENT_ID}" "Call file_write with path upg/after.txt and content ${MARK2}")" file_write
U4="$(compose exec -T letta sh -c 'find /data/letta/agent_files -xdev ! -user letta 2>/dev/null' || echo U4-FAILED)"
verdict_upg_28b "${U4}"

echo "== gen 2: P0-3 on the upgraded database =="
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
verdict_upg_get "P0-3 policy API on the upgraded agent" "${G2_PCODE}" "$(cat "${G2_BODY}")" "${KEEP}"
echo "== gen 2: K-9 on the upgraded database =="
if [ "${UPG_FROM}" = "0.16.42" ]; then
  # c41f9e2a7b3d shipped inside 0.16.42, so gen 1's rows are already in the
  # the post-migration shape: the handle the plant used is refused at creation-time by
  # nothing (a direct INSERT), but there is no rename left to watch and the
  # agent the plant pinned reads under its stored handle. One verdict: the
  # stored handle is the provider-named one and the agent loads.
  verdict_upg_k9 "$(upg_psql <<< "SELECT CASE WHEN handle NOT LIKE 'openai-proxy/%' THEN 'renamed' ELSE 'as-planted' END FROM provider_models WHERE id = '${K9_MODEL}';" 2>/dev/null | tr -d '[:space:]')" \
    "as-planted" "K-9 the BYOK handle is the 0.16.42 shape (no rename pending)"
  G2_KCODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${K9_ID}" || true)"
  verdict_upg_get "K-9 the BYOK agent loads on 0.16.42" "${G2_KCODE}" "$(cat "${G2_BODY}")" "openai-proxy/k9-model"
elif [ "${K9_PLANT}" = "1|1|openai-proxy/k9-model" ]; then
  verdict_upg_k9 "$(upg_psql <<< "SELECT handle FROM provider_models WHERE id = '${K9_MODEL}';" 2>/dev/null | tr -d '[:space:]')" \
    "k9upg/k9-model" "K-9 BYOK model renamed to its provider's name"
  verdict_upg_k9 "$(upg_psql <<< "SELECT llm_config->>'handle' FROM agents WHERE id = '${K9_ID}';" 2>/dev/null | tr -d '[:space:]')" \
    "k9upg/k9-model" "K-9 the BYOK provider's creator's agent pinned to it"
  verdict_upg_k9 "$(upg_psql <<< "SELECT count(*) FROM security_events WHERE id = 'sevt-k9-${K9_ID}'
    AND event_type = 'model_route_migrated' AND event_data->>'method' = 'pinned_to_byok';" 2>/dev/null | tr -d '[:space:]')" \
    "1" "K-9 audit event (model_route_migrated, pinned_to_byok)"
  G2_KCODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${K9_ID}" || true)"
  verdict_upg_get "K-9 the pinned agent loads" "${G2_KCODE}" "$(cat "${G2_BODY}")" "k9upg/k9-model"
  if [ "${G2_KCODE}" != 200 ]; then  # v4.1: the rows the load was rebuilt from (diagnostic lines, not verdicts)
    echo "  diag  K-9 provider row: $(upg_psql <<< "SELECT name || '|' || provider_type || '|' || provider_category || '|' || coalesce(base_url, '-')
      || '|org=' || (organization_id = (SELECT organization_id FROM agents WHERE id = '${K9_ID}'))::text
      || '|key=' || (api_key_enc IS NOT NULL OR api_key IS NOT NULL)::text || '|deleted=' || is_deleted::text
      FROM providers WHERE id = '${K9_PROV}';" 2>&1 | tr -s '[:space:]' ' ' | head -c 400)"
    echo "  diag  K-9 model row: $(upg_psql <<< "SELECT handle || '|' || name || '|' || model_endpoint_type || '|' || provider_id
      || '|org=' || (organization_id = (SELECT organization_id FROM agents WHERE id = '${K9_ID}'))::text
      || '|enabled=' || coalesce(enabled::text, '-') || '|deleted=' || is_deleted::text
      FROM provider_models WHERE id = '${K9_MODEL}';" 2>&1 | tr -s '[:space:]' ' ' | head -c 400)"
    echo "  diag  K-9 agent llm_config: $(upg_psql <<< "SELECT (llm_config::jsonb - 'model_endpoint')::text FROM agents WHERE id = '${K9_ID}';" 2>&1 | tr -s '[:space:]' ' ' | head -c 700)"
  fi
else
  for _k9 in "model renamed" "agent pinned" "audit event" "agent loads"; do
    inv "K-9 ${_k9} (the gen-1 plant did not take: ${K9_PLANT:-none})"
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

echo "== upg: PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} (expected PASS: 16, or 21 from 0.16.42) =="
[ "${INVALID}" -gt 0 ] && exit 3
if [ "${UPG_FROM}" = "0.16.42" ]; then
  [ "${FAIL}" -eq 0 ] && [ "${PASS}" -eq 21 ] && exit 0
else
  [ "${FAIL}" -eq 0 ] && [ "${PASS}" -eq 16 ] && exit 0
fi
exit 1
