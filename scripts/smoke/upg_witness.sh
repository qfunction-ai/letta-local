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
# Verdicts: PASS / FAIL / INVALID (no observation). Exit 0 only when every
# verdict PASSes; 3 when any is INVALID; 1 otherwise. The ledger lines
# (images, volumes, agent ID) are printed for the evidence file.
#
# Usage (from repo root; the images must already exist):
#   OLD_IMAGE=letta-local:v0.16.40.1 NEW_IMAGE=letta-local:smoke scripts/smoke/upg_witness.sh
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
    *)       inv "$1 (unparsable response — nothing observed)" ;;
  esac
}

# $1 = label, $2 = HTTP code, $3 = body, $4 = marker that must be in the body
verdict_upg_get() {
  case "$2" in
    ''|000) inv "$1 (no HTTP response)" ;;
    200) if grep -qF -- "$4" <<< "$3"; then ok "$1 (HTTP 200, marker intact)"; else bad "$1 (HTTP 200 but the gen-1 marker is missing)"; fi ;;
    *) bad "$1 (HTTP $2: $(head -c 160 <<< "$3"))" ;;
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
  _want PASS    "GET 200 + marker"        verdict_upg_get "g" 200 '{"id":"agent-1","memory":"upg-marker-1"}' upg-marker-1
  _want FAIL    "GET 200, marker lost"    verdict_upg_get "g" 200 '{"id":"agent-1"}' upg-marker-1
  _want FAIL    "GET 400 (refused)"       verdict_upg_get "g" 400 '{"detail":"stored llm_config failed re-validation"}' upg-marker-1
  _want FAIL    "GET 404 (agent gone)"    verdict_upg_get "g" 404 '{"detail":"not found"}' upg-marker-1
  _want INVALID "GET no response"         verdict_upg_get "g" 000 '' upg-marker-1
  _want PASS    "file intact"             verdict_upg_file "f" "upg-marker-1" upg-marker-1
  _want FAIL    "file lost"               verdict_upg_file "f" "" upg-marker-1
  _want INVALID "file read failed"        verdict_upg_file "f" "UPG-READ-FAILED" upg-marker-1
  _want PASS    "28b clean"               verdict_upg_28b ""
  _want FAIL    "28b root-owned entry"    verdict_upg_28b "/data/letta/agent_files/agent-1/upg/notes.txt"
  _want INVALID "28b dump failed"         verdict_upg_28b "U4-FAILED"
  echo "== self-test: ${SF} failed =="
  [ "${SF}" = 0 ] && exit 0 || exit 1
fi

: "${OLD_IMAGE:?set OLD_IMAGE (the shipped image, e.g. built from tag v0.16.40.1)}"
: "${NEW_IMAGE:?set NEW_IMAGE (the release-head image)}"
PORT="${UPG_PORT:-8287}"
export SMOKE_PORT="${PORT}"
BASE="http://localhost:${PORT}"
PASSWORD="${SMOKE_PASSWORD:-smoke-test-password}"
PROJECT="upg-smoke"
MARK="upg-marker-$(date +%s)-$$"
MARK2="${MARK}-after"
H=(-H "Authorization: Bearer ${PASSWORD}" -H "User-Agent: letta-client/1.0")

cd "$(dirname "$0")/../.."
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
OVR="$(mktemp -d)"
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

echo "== ledger =="
echo "  OLD_IMAGE=${OLD_IMAGE} id=$(docker image inspect --format '{{.Id}}' "${OLD_IMAGE}" 2>/dev/null || echo MISSING)"
echo "  NEW_IMAGE=${NEW_IMAGE} id=$(docker image inspect --format '{{.Id}}' "${NEW_IMAGE}" 2>/dev/null || echo MISSING)"
# v2: OLD_IMAGE provenance — its startup.sh must be v0.16.40.1's, byte for byte.
OLD_SS="$(docker run --rm --entrypoint sha256sum "${OLD_IMAGE}" /app/letta/server/startup.sh 2>/dev/null | cut -c1-64)"
TAG_SS="$(git show v0.16.40.1:letta/server/startup.sh 2>/dev/null | sha256 | cut -c1-64)"
echo "  OLD_IMAGE startup.sh sha256=${OLD_SS:-unavailable}; tag v0.16.40.1 startup.sh sha256=${TAG_SS:-unavailable}"
if [ -z "${OLD_SS}" ] || [ -z "${TAG_SS}" ] || [ "${OLD_SS}" != "${TAG_SS}" ]; then
  inv "OLD_IMAGE is not proven to be v0.16.40.1 (startup.sh hash missing or different)"; exit 3
fi
reset_volumes

echo "== gen 1: ${OLD_IMAGE} (.40.1 layout: upg-old at /root/.letta) =="
GEN=gen1
SMOKE_IMAGE="${OLD_IMAGE}" compose up -d letta >/dev/null || { inv "gen-1 compose up failed"; exit 3; }
wait_health || { inv "gen-1 server never became healthy"; exit 3; }
AGENT_ID="$(curl -s -f -X POST "${BASE}/v1/agents/" "${H[@]}" -H "Content-Type: application/json" \
  -d "{\"model\": \"ollama/nemotron-3-nano:4b\", \"embedding\": \"ollama/embeddinggemma:latest\", \"model_settings\": {\"provider_type\": \"ollama\", \"temperature\": 0.0}, \"tools\": [\"file_write\"], \"tool_rules\": [{\"type\": \"run_first\", \"tool_name\": \"file_write\"}], \"memory_blocks\": [{\"label\": \"persona\", \"value\": \"You are a helpful assistant. Call the requested tool when asked.\"}, {\"label\": \"human\", \"value\": \"${MARK}\"}]}" \
  | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
[ -n "${AGENT_ID}" ] || { inv "gen-1 agent creation failed"; exit 3; }
echo "  AGENT_ID=${AGENT_ID}"
verdict_upg_tool "gen-1 tool run" "$(say_tool "${AGENT_ID}" "Call file_write with path upg/notes.txt and content ${MARK}")" file_write
G1_FILE="$(compose exec -T letta sh -c "cat /root/.letta/agent_files/${AGENT_ID}/upg/notes.txt" 2>/dev/null || echo UPG-READ-FAILED)"
verdict_upg_file "gen-1 file written" "${G1_FILE}" "${MARK}"
compose down >/dev/null 2>&1   # NO -v: the named volumes must survive
echo "  volumes: $(docker volume ls --filter "label=com.docker.compose.project=${PROJECT}" --format '{{.Name}}' | tr '\n' ' ')"

echo "== migration (the startup banner's steps): cp -a upg-old -> smoke-data =="
docker run --rm --entrypoint sh -v "${PROJECT}_upg-old:/from" -v "${PROJECT}_smoke-data:/to" "${NEW_IMAGE}" \
  -c 'cp -a /from/. /to/' || { inv "migration copy failed"; exit 3; }
echo "  migrated: ${PROJECT}_upg-old -> ${PROJECT}_smoke-data"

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
rm -f "${G2_BODY}"

echo "== upg: PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} (expected 7 PASS) =="
[ "${INVALID}" -gt 0 ] && exit 3
[ "${FAIL}" -eq 0 ] && [ "${PASS}" -eq 7 ] && exit 0
exit 1
