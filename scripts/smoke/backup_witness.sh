#!/usr/bin/env bash
# Backup and restore witness (v0.16.43 item 4; reviewer-authored, Protocol v1.2).
#
# The documented backup for the image's internal Postgres works end to end:
#   gen 1 (IMAGE, NO LETTA_ENCRYPTION_KEY — since v0.16.44 the startup generates the key into
#          /data/letta/keys/encryption_key): an agent with a marker in a memory block and an
#          encrypted agent secret (a canary), a tool run that writes an agent file, a saved policy.
#   backup: stop the stack, tar both volumes (PGDATA and /data/letta, WITHOUT ./keys) to the host,
#          and tar keys/ as a SEPARATE archive — one stolen data archive must not hold the key too.
#   wipe:   compose down -v. The volumes must be gone (a positive control for the restore).
#   restore: untar into new volumes, untar keys/ back (dir 0700, file 0600), start gen 2 with the
#          SAME restored key file (no LETTA_ENCRYPTION_KEY): the same agent loads, its memory,
#          file and policy are back, a tool runs, the secret decrypts to the canary,
#          `alembic check` is clean, and the server log holds no database password.
#   gen 3: the same restored volumes WITHOUT keys/ and with a DIFFERENT LETTA_ENCRYPTION_KEY:
#          the preflight finds the key mismatch and the container enters maintenance mode —
#          /v1/health answers 503 {"status":"maintenance","reason":"key_mismatch"} and no
#          garbage reaches any tool (the server never starts).
#   BKP_ENV_KEY=1 keeps the pre-1.2 compose variant: gen 1/2 run with LETTA_ENCRYPTION_KEY=K1
#          instead of the generated key file (then keys/ is not backed up or restored).
# Verdicts: PASS / FAIL / INVALID (no observation). Exit 0 only when all 12 PASS; 3 when any is
# INVALID; 1 otherwise. The ledger (image, volumes, archive hashes, agent id) is for the evidence file.
#
# v1.1: the log verdict scans the container log too, and needs a non-empty log (a positive control).
# v1.2: the key lives in /data/letta/keys/encryption_key (generated); keys/ is backed up separately
#       and excluded from the data tarball; the wrong-key generation expects maintenance mode.
# Usage (from repo root; the image must already exist):
#   IMAGE=letta-local:v043-dev scripts/smoke/backup_witness.sh
#   BKP_SELF_TEST=1 scripts/smoke/backup_witness.sh     # verdict canaries only, no Docker
set -uo pipefail

PASS=0; FAIL=0; INVALID=0
ok()   { echo "  PASS  $1"; PASS=$((PASS + 1)); }
bad()  { echo "  FAIL  $1"; FAIL=$((FAIL + 1)); }
inv()  { echo "  INVALID  $1"; INVALID=$((INVALID + 1)); }
EXPECTED=12

# $1 = label, $2 = response JSON, $3 = tool name
verdict_bkp_tool() {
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
verdict_bkp_get() {
  case "$2" in
    ''|000) inv "$1 (no HTTP response)" ;;
    200) if grep -qF -- "$4" <<< "$3"; then ok "$1 (HTTP 200, marker intact)"; else bad "$1 (HTTP 200 but the gen-1 marker is missing)"; fi ;;
    *) bad "$1 (HTTP $2: $(tr -s '[:space:]' ' ' <<< "$3" | head -c 700))" ;;
  esac
}

# $1 = label, $2 = file content read back, $3 = expected marker
verdict_bkp_file() {
  if grep -q "BKP-READ-FAILED" <<< "$2"; then inv "$1 (could not read the file back)";
  elif grep -qF -- "$3" <<< "$2"; then ok "$1 (the gen-1 file is present with its content)";
  else bad "$1 (the gen-1 file is missing or changed)"; fi
}

# $1 = the project's volumes still listed after the wipe (one per line)
verdict_bkp_wiped() {
  if grep -q "BKP-LIST-FAILED" <<< "$1"; then inv "wipe (docker volume ls failed)";
  elif [ -z "$1" ]; then ok "wipe: compose down -v removed every volume of the stack";
  else bad "wipe: volumes survived the wipe, so the restore would prove nothing ($(tr '\n' ' ' <<< "$1"))"; fi
}

# $1 = the decrypt probe's output inside the container, $2 = the canary
verdict_bkp_secret() {
  case "$1" in
    "") inv "restored secret (the decrypt probe gave no answer)" ;;
    "PLAIN:$2") ok "restored secret decrypts to the gen-1 value with the same key" ;;
    PLAIN:*) bad "restored secret decrypts to a different value" ;;
    ERROR:DECRYPT-REFUSED) bad "restored secret does not decrypt with the same key" ;;
    ERROR:no-row) inv "restored secret (no row: the probe could not read the secret — nothing observed)" ;;
    ERROR:*) inv "restored secret (the probe failed: $(head -c 200 <<< "$1"))" ;;
    *) bad "restored secret does not decrypt with the same key ($(head -c 200 <<< "$1"))" ;;
  esac
}

# $1 = "<http code>|<response body>" of /v1/health under the wrong key
verdict_bkp_maintenance() {
  local __c="${1%%|*}" __b="${1#*|}"
  case "$1" in
    *"|"*) ;;
    *) inv "wrong key (no code|body observation: $(head -c 120 <<< "$1"))"; return ;;
  esac
  # PASS only on the SPECIFIC maintenance answer: HTTP 503 with the JSON
  # body naming key_mismatch. 200 (server started — garbage risk), any
  # other code, or no response at all is FAIL or INVALID, never PASS.
  if [ "${__c}" = "503" ] && grep -q '"status" *: *"maintenance"' <<< "${__b}" && grep -q 'key_mismatch' <<< "${__b}"; then
    ok "wrong key: the container enters maintenance mode (503, reason key_mismatch) — no garbage"
  elif [ "${__c}" = "200" ]; then
    bad "wrong key: the server started and serves (HTTP 200) instead of refusing"
  elif [ "${__c}" = "" ] || [ "${__c}" = "000" ]; then
    inv "wrong key (no HTTP response — nothing observed)"
  else
    bad "wrong key: expected maintenance 503 key_mismatch, got HTTP ${__c}: $(head -c 300 <<< "${__b}")"
  fi
}

# $1 = "<lines holding the database password>|<bytes of log scanned>" (v1.1: the byte count is the positive
# control: an empty or missing log can't pass as clean)
verdict_bkp_log() {
  local __n="${1%%|*}" __b="${1#*|}"
  case "$1" in
    *"|"*) ;;
    *) inv "log scan (no count: $(head -c 120 <<< "$1"))"; return ;;
  esac
  if ! [[ "${__n}" =~ ^[0-9]+$ && "${__b}" =~ ^[0-9]+$ ]]; then inv "log scan (no count: $(head -c 120 <<< "$1"))";
  elif [ "${__b}" -eq 0 ]; then inv "log scan (no log was written to scan — nothing observed)";
  elif [ "${__n}" -eq 0 ]; then ok "the restored server's logs (${__b} bytes) hold no database password";
  else bad "the restored server's logs hold the database password (${__n} lines)"; fi
}

_mask_db_urls() { sed -E 's#(://[^:@/[:space:]]*:)[^@[:space:]]+@#\1<redacted>@#g'; }

# $1 = `alembic check` exit code, $2 = its output (masked here before printing)
verdict_bkp_alembic() {
  local __o
  __o="$(printf '%s\n' "$2" | _mask_db_urls)"
  if [ "$1" = "0" ] && grep -q "No new upgrade operations detected" <<< "${__o}"; then
    ok "alembic check on the restored database: no drift"
  elif grep -q "New upgrade operations detected" <<< "${__o}"; then
    bad "alembic check on the restored database: drift ($(grep -oE 'Detected [^[]*' <<< "${__o}" | head -8 | tr '\n' ';' | head -c 600))"
  else
    inv "alembic check on the restored database did not run (exit $1): $(tail -n 3 <<< "${__o}" | tr '\n' ' ' | head -c 300)"
  fi
}

if [ "${BKP_SELF_TEST:-0}" = "1" ]; then
  echo "== backup_witness self-test (verdict canaries) =="
  SF=0
  _want() {  # $1 = PASS|FAIL|INVALID, $2 = desc, rest = command
    local w="$1" d="$2"; shift 2
    local out; out="$("$@")"
    if [ "$(grep -cE "^  ${w}  " <<< "${out}")" = 1 ] && [ "$(grep -cE '^  (PASS|FAIL|INVALID)  ' <<< "${out}")" = 1 ]; then
      echo "  ok    ${d}"; else echo "  BAD   ${d} (got: ${out})"; SF=$((SF + 1)); fi
  }
  _tc='{"message_type":"tool_call_message","tool_call":{"name":"file_write","arguments":"{}","tool_call_id":"b1"}}'
  _want PASS    "tool success"              verdict_bkp_tool "t" '{"messages":['"${_tc}"',{"message_type":"tool_return_message","tool_return":"ok","status":"success","tool_call_id":"b1"}]}' file_write
  _want FAIL    "tool error"                verdict_bkp_tool "t" '{"messages":['"${_tc}"',{"message_type":"tool_return_message","tool_return":"PermissionError","status":"error","tool_call_id":"b1"}]}' file_write
  _want INVALID "no tool call"              verdict_bkp_tool "t" '{"messages":[{"message_type":"assistant_message","content":"done"}]}' file_write
  _want INVALID "empty response"            verdict_bkp_tool "t" '' file_write
  _want PASS    "GET 200 + marker"          verdict_bkp_get "g" 200 '{"id":"agent-1","memory":"bkp-marker-1"}' bkp-marker-1
  _want FAIL    "GET 200, marker lost"      verdict_bkp_get "g" 200 '{"id":"agent-1"}' bkp-marker-1
  _want FAIL    "GET 404"                   verdict_bkp_get "g" 404 '{"detail":"not found"}' bkp-marker-1
  _want INVALID "GET no response"           verdict_bkp_get "g" 000 '' bkp-marker-1
  _want PASS    "file intact"               verdict_bkp_file "f" "bkp-marker-1" bkp-marker-1
  _want FAIL    "file lost"                 verdict_bkp_file "f" "" bkp-marker-1
  _want INVALID "file read failed"          verdict_bkp_file "f" "BKP-READ-FAILED" bkp-marker-1
  _want PASS    "wipe removed all"          verdict_bkp_wiped ""
  _want FAIL    "wipe left a volume"        verdict_bkp_wiped "bkp-smoke_smoke-data"
  _want INVALID "wipe list failed"          verdict_bkp_wiped "BKP-LIST-FAILED"
  _want PASS    "secret same key"           verdict_bkp_secret "PLAIN:bkp-canary-1" bkp-canary-1
  _want FAIL    "secret other value"        verdict_bkp_secret "PLAIN:other" bkp-canary-1
  _want FAIL    "secret decrypt refused"    verdict_bkp_secret "ERROR:DECRYPT-REFUSED" bkp-canary-1
  _want INVALID "secret no row"             verdict_bkp_secret "ERROR:no-row" bkp-canary-1
  _want INVALID "secret probe import broke" verdict_bkp_secret "ERROR:ModuleNotFoundError" bkp-canary-1
  _want INVALID "secret no answer"          verdict_bkp_secret "" bkp-canary-1
  _want PASS    "wrong key: maintenance"    verdict_bkp_maintenance '503|{"status":"maintenance","reason":"key_mismatch"}'
  _want FAIL    "wrong key: server started" verdict_bkp_maintenance '200|{"status":"ok"}'
  _want FAIL    "wrong key: other code"     verdict_bkp_maintenance '500|internal error'
  _want INVALID "wrong key: no response"    verdict_bkp_maintenance '000|'
  _want INVALID "wrong key: malformed"      verdict_bkp_maintenance "no-pipe-here"
  _want PASS    "log clean"                 verdict_bkp_log "0|5120"
  _want FAIL    "log leaks"                 verdict_bkp_log "2|5120"
  _want INVALID "log empty (no control)"    verdict_bkp_log "0|0"
  _want INVALID "log no count"              verdict_bkp_log "grep: error"
  _want PASS    "alembic clean"             verdict_bkp_alembic 0 "No new upgrade operations detected."
  _want FAIL    "alembic drift"             verdict_bkp_alembic 255 "FAILED: New upgrade operations detected: [x]"
  _want INVALID "alembic did not run"       verdict_bkp_alembic 1 "OperationalError"
  _bpw="$(printf 'pl%s' 'anted-bkp')"
  _bpu="postgresql+pg8000://letta:"  # split so the secret scans don't match this line
  _bpu+="${_bpw}@localhost:5432/letta"
  if verdict_bkp_alembic 1 "Using database:  ${_bpu}" | grep -F "${_bpw}" >/dev/null; then
    echo "  BAD   alembic verdict printed the planted password"; SF=$((SF + 1)); else echo "  ok    alembic verdict masks the password"; fi
  echo "== self-test: ${SF} failed =="
  [ "${SF}" = 0 ] && exit 0 || exit 1
fi

: "${IMAGE:?set IMAGE (the release-head image)}"
PORT="${BKP_PORT:-8288}"
export SMOKE_PORT="${PORT}"
BASE="http://localhost:${PORT}"
BEARER="${SMOKE_PASSWORD:-smoke-test-password}"
PROJECT="bkp-smoke"
MARK="bkp-marker-$(date +%s)-$$"
CANARY="bkp-canary-$(head -c 8 /dev/urandom | od -An -tx1 | tr -d ' \n')"
K1="$(head -c 32 /dev/urandom | base64 | tr -d '\n')"
K2="$(head -c 32 /dev/urandom | base64 | tr -d '\n')"
# The base compose file interpolates VLLM_API_KEY from the N3_CANARY variable
# (required, runtime-generated in the smoke rig). This witness never uses the
# VLLM endpoint; it generates its own canary for the interpolation so
# `compose up` succeeds with an unguessable value.
N3_CANARY="vllmkey-canary-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
export N3_CANARY
H=(-H "Authorization: Bearer ${BEARER}" -H "User-Agent: letta-client/1.0")

cd "$(dirname "$0")/../.." || exit 1
sha256() { if command -v sha256sum >/dev/null 2>&1 && [ "$#" -gt 0 ]; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
OVR="$(mktemp -d)"
ARCH="$(mktemp -d)"
cat > "${OVR}/bkp.yml" <<'YML'
services:
  letta:
    volumes:
      - bkp-pgdata:/var/lib/postgresql/data
volumes:
  bkp-pgdata:
YML
compose() { docker compose -f scripts/smoke/docker-compose.smoke.yml -f "${OVR}/bkp.yml" -p "${PROJECT}" "$@"; }
project_volumes() { docker volume ls --filter "label=com.docker.compose.project=${PROJECT}" --format '{{.Name}}'; }
reset_volumes() {
  compose down -v >/dev/null 2>&1 || true
  docker volume rm "${PROJECT}_smoke-data" "${PROJECT}_bkp-pgdata" >/dev/null 2>&1 || true
}
trap 'reset_volumes; rm -rf "${OVR}" "${ARCH}"' EXIT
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
bkp_psql() {  # SQL on stdin, inside the letta container; the generated password is read there, never argv
  compose exec -T letta sh -c 'PGPASSWORD=$(cat "${LETTA_DIR:-/data/letta}/pg_password") exec psql -h localhost -U letta -d letta -tA -v ON_ERROR_STOP=1'
}
decrypt_probe() {  # prints PLAIN:<value> or ERROR:<type> for the agent secret, with the container's key
  local enc
  enc="$(bkp_psql <<< "SELECT value_enc FROM agent_environment_variables WHERE key = 'BKP_SECRET';" 2>/dev/null | tr -d '[:space:]')"
  [ -n "${enc}" ] || { echo "ERROR:no-row"; return; }
  compose exec -T letta sh -c 'cd /app && exec python -c "
import sys
from letta.schemas.secret import Secret
try:
    print(\"PLAIN:\" + str(Secret.from_encrypted(sys.stdin.read().strip()).get_plaintext()))
except ValueError as e:
    # the real wrong-key path: a MARKED value that fails to decrypt
    # raises ValueError(Failed to decrypt data) — tag it specifically so
    # the verdict can tell refusal apart from a broken probe
    print(\"ERROR:DECRYPT-REFUSED\" if \"Failed to decrypt data\" in str(e) else \"ERROR:\" + type(e).__name__)
except Exception as e:
    print(\"ERROR:\" + type(e).__name__)
"' <<< "${enc}" 2>/dev/null | tail -1
}

echo "== ledger =="
echo "  IMAGE=${IMAGE} id=$(docker image inspect --format '{{.Id}}' "${IMAGE}" 2>/dev/null || echo MISSING)"
# v1.2: BKP_ENV_KEY=1 keeps the pre-1.2 compose variant (gen 1/2 with
# LETTA_ENCRYPTION_KEY=K1 instead of the generated key file — then keys/
# is neither backed up nor restored).
ENV_KEY_MODE="${BKP_ENV_KEY:-0}"
reset_volumes

echo "== gen 1: ${IMAGE}, generated key =="
if [ "${ENV_KEY_MODE}" = "1" ]; then
  LETTA_ENCRYPTION_KEY="${K1}" SMOKE_IMAGE="${IMAGE}" compose up -d letta >/dev/null || { inv "gen-1 compose up failed"; exit 3; }
else
  SMOKE_IMAGE="${IMAGE}" compose up -d letta >/dev/null || { inv "gen-1 compose up failed"; exit 3; }
fi
wait_health || { inv "gen-1 server never became healthy"; exit 3; }
AGENT_ID="$(curl -s -f -X POST "${BASE}/v1/agents/" "${H[@]}" -H "Content-Type: application/json" \
  -d "{\"model\": \"ollama/nemotron-3-nano:4b\", \"embedding\": \"ollama/embeddinggemma:latest\", \"model_settings\": {\"provider_type\": \"ollama\", \"temperature\": 0.0}, \"tools\": [\"file_write\"], \"tool_rules\": [{\"type\": \"run_first\", \"tool_name\": \"file_write\"}], \"secrets\": {\"BKP_SECRET\": \"${CANARY}\"}, \"memory_blocks\": [{\"label\": \"persona\", \"value\": \"You are a helpful assistant. Call the requested tool when asked.\"}, {\"label\": \"human\", \"value\": \"${MARK}\"}]}" \
  | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
[ -n "${AGENT_ID}" ] || { inv "gen-1 agent creation failed"; exit 3; }
echo "  AGENT_ID=${AGENT_ID}"
verdict_bkp_tool "gen-1 tool run" "$(say_tool "${AGENT_ID}" "Call file_write with path bkp/notes.txt and content ${MARK}")" file_write
G1_FILE="$(compose exec -T letta sh -c "cat /data/letta/agent_files/${AGENT_ID}/bkp/notes.txt" 2>/dev/null || echo BKP-READ-FAILED)"
verdict_bkp_file "gen-1 file written" "${G1_FILE}" "${MARK}"
KEEP="bkp-kept-${MARK}"
P_CODE="$(curl -s -o /dev/null -w '%{http_code}' -X PUT "${BASE}/v1/agents/${AGENT_ID}/policy" "${H[@]}" \
  -H "Content-Type: application/json" -d "{\"denied_tools\": [\"${KEEP}\"]}" || true)"
echo "  gen-1 policy PUT: HTTP ${P_CODE}"
G1_ENC="$(bkp_psql <<< "SELECT left(value_enc, 7) FROM agent_environment_variables WHERE key = 'BKP_SECRET';" 2>/dev/null | tr -d '[:space:]')"
echo "  gen-1 secret stored as (want enc:v1:): ${G1_ENC:-none}"
[ "${G1_ENC}" = "enc:v1:" ] || { inv "the gen-1 secret is not stored encrypted (${G1_ENC:-none}), so the key part proves nothing"; exit 3; }
[ "$(decrypt_probe)" = "PLAIN:${CANARY}" ] || { inv "the decrypt probe does not work on gen 1, so it proves nothing after the restore"; exit 3; }

echo "== backup: stop, then tar both volumes (data WITHOUT ./keys), keys/ separately =="
compose stop letta >/dev/null 2>&1 || { inv "compose stop failed"; exit 3; }
for v in smoke-data bkp-pgdata; do
  docker run --rm --entrypoint sh -v "${PROJECT}_${v}:/v:ro" -v "${ARCH}:/b" "${IMAGE}" -c "tar czf /b/${v}.tgz --exclude='./keys' -C /v ." \
    || { inv "backup of ${v} failed"; exit 3; }
  echo "  archive ${v}.tgz: $(wc -c < "${ARCH}/${v}.tgz" | tr -d ' ') bytes, sha256 $(sha256 "${ARCH}/${v}.tgz" | cut -c1-64)"
done
if [ "${ENV_KEY_MODE}" != "1" ]; then
  docker run --rm --entrypoint sh -v "${PROJECT}_smoke-data:/v:ro" -v "${ARCH}:/b" "${IMAGE}" -c "tar czf /b/keys.tgz -C /v ./keys" \
    || { inv "backup of keys/ failed"; exit 3; }
  echo "  archive keys.tgz: $(wc -c < "${ARCH}/keys.tgz" | tr -d ' ') bytes, sha256 $(sha256 "${ARCH}/keys.tgz" | cut -c1-64)"
fi

echo "== wipe: compose down -v =="
compose down -v >/dev/null 2>&1
verdict_bkp_wiped "$(project_volumes 2>/dev/null || echo BKP-LIST-FAILED)"

echo "== restore: new volumes, untar, keys/ back (0700/0600), then gen 2 with the same key =="
compose run --rm --no-deps --entrypoint sh -v "${ARCH}:/b:ro" letta \
  -c 'tar xzpf /b/smoke-data.tgz -C /data/letta && tar xzpf /b/bkp-pgdata.tgz -C /var/lib/postgresql/data' >/dev/null 2>&1 \
  || { inv "restore (untar into new volumes) failed"; exit 3; }
if [ "${ENV_KEY_MODE}" != "1" ]; then
  compose run --rm --no-deps --entrypoint sh -v "${ARCH}:/b:ro" letta \
    -c 'tar xzpf /b/keys.tgz -C /data/letta && chmod 700 /data/letta/keys && chmod 600 /data/letta/keys/encryption_key && chown root:root /data/letta/keys /data/letta/keys/encryption_key' >/dev/null 2>&1 \
    || { inv "restore (keys/ back at 0700/0600) failed"; exit 3; }
fi
if [ "${ENV_KEY_MODE}" = "1" ]; then
  LETTA_ENCRYPTION_KEY="${K1}" SMOKE_IMAGE="${IMAGE}" compose up -d letta >/dev/null || { inv "gen-2 compose up failed"; exit 3; }
else
  SMOKE_IMAGE="${IMAGE}" compose up -d letta >/dev/null || { inv "gen-2 compose up failed"; exit 3; }
fi
wait_health || { inv "gen-2 server never became healthy"; exit 3; }
G2_BODY="$(mktemp)"
G2_CODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}" || true)"
verdict_bkp_get "restored: GET the same agent ID" "${G2_CODE}" "$(cat "${G2_BODY}")" "\"${AGENT_ID}\""
G2_BCODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}/core-memory/blocks/human" || true)"
verdict_bkp_get "restored: memory block intact" "${G2_BCODE}" "$(cat "${G2_BODY}")" "${MARK}"
G2_FILE="$(compose exec -T letta sh -c "cat /data/letta/agent_files/${AGENT_ID}/bkp/notes.txt" 2>/dev/null || echo BKP-READ-FAILED)"
verdict_bkp_file "restored: agent file present" "${G2_FILE}" "${MARK}"
G2_PCODE="$(curl -s -o "${G2_BODY}" -w '%{http_code}' "${H[@]}" "${BASE}/v1/agents/${AGENT_ID}/policy" || true)"
verdict_bkp_get "restored: policy reads back" "${G2_PCODE}" "$(cat "${G2_BODY}")" "${KEEP}"
verdict_bkp_tool "restored: tool run" "$(say_tool "${AGENT_ID}" "Call file_write with path bkp/after.txt and content ${MARK}-after")" file_write
verdict_bkp_secret "$(decrypt_probe)" "${CANARY}"
R_OUT="$(compose exec -T letta sh -c \
  'cd /app && LETTA_PG_URI="postgresql://letta:$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null)@localhost:5432/letta" exec alembic check' 2>&1)"
verdict_bkp_alembic "$?" "${R_OUT}"
unset R_OUT
# v1.1: the server's file logs (scanned in the container) and its container log (scanned on the host, with the
# password in a 0600 temp file passed to grep -f, never argv); the byte counts are the positive control.
LOG_FILE="$(mktemp)"; PW_FILE="$(mktemp)"; chmod 600 "${PW_FILE}"
compose logs --no-color letta > "${LOG_FILE}" 2>&1
compose exec -T letta sh -c 'cat "${LETTA_DIR:-/data/letta}/pg_password"' > "${PW_FILE}" 2>/dev/null
IN_C="$(compose exec -T letta sh -c 'pw=$(cat "${LETTA_DIR:-/data/letta}/pg_password"); [ -n "$pw" ] || { echo none; exit; }; d="${LETTA_DIR:-/data/letta}/logs"; n=$(grep -rF -- "$pw" "$d" 2>/dev/null | wc -l | tr -d " "); b=$(cat "$d"/* 2>/dev/null | wc -c | tr -d " "); echo "$n|$b"' 2>/dev/null || echo BKP-LOG-FAILED)"
if [ -s "${PW_FILE}" ] && [[ "${IN_C}" =~ ^[0-9]+\|[0-9]+$ ]]; then
  H_N="$(grep -cFf "${PW_FILE}" "${LOG_FILE}" || true)"; H_B="$(wc -c < "${LOG_FILE}" | tr -d ' ')"
  LOG_ARG="$(( ${IN_C%%|*} + H_N ))|$(( ${IN_C#*|} + H_B ))"
else
  LOG_ARG="${IN_C:-none}"
fi
verdict_bkp_log "${LOG_ARG}"
rm -f "${LOG_FILE}" "${PW_FILE}"

echo "== gen 3: the restored volumes WITHOUT keys/ and with a different key K2 =="
compose down >/dev/null 2>&1   # NO -v
# v1.2: remove the restored key file so only K2 is known; the preflight
# must refuse and the container must enter maintenance mode.
compose run --rm --no-deps --entrypoint sh letta -c 'rm -rf /data/letta/keys' >/dev/null 2>&1 \
  || { inv "gen-3 (removing keys/) failed"; exit 3; }
LETTA_ENCRYPTION_KEY="${K2}" SMOKE_IMAGE="${IMAGE}" compose up -d letta >/dev/null || { inv "gen-3 compose up failed"; exit 3; }
G3_HEALTH=""
for _ in $(seq 1 60); do
  G3_CODE="$(curl -s -o /dev/null -w '%{http_code}' "${BASE}/v1/health" 2>/dev/null || true)"
  [ "${G3_CODE}" = "503" ] && break
  sleep 2
done
G3_HEALTH="${G3_CODE}|$(curl -s "${BASE}/v1/health" 2>/dev/null | head -c 400)"
verdict_bkp_maintenance "${G3_HEALTH}"
rm -f "${G2_BODY}"

echo "== bkp: PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} (expected ${EXPECTED} PASS) =="
[ "${INVALID}" -gt 0 ] && exit 3
[ "${FAIL}" -eq 0 ] && [ "${PASS}" -eq "${EXPECTED}" ] && exit 0
exit 1
