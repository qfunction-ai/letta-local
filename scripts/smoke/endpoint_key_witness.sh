#!/usr/bin/env bash
# v0.16.42 K-8 witness (reviewer-authored): a server-held key goes only to the
# endpoint the server configured for it, on a real image.
#
# One stack, its own compose project (k8-smoke, port 8287). The server gets a
# canary OpenAI key, and OPENAI_BASE_URL points at a key sink's first port
# (keysink:8080). The sink's second port (keysink:8081) stands in for an
# endpoint the server did not configure. The sink records every request's
# port, path and headers (scripts/smoke/key_sink.py).
#   K8.0  control: 8080 received the canary (the startup model sync), so the
#         sink sees keys and the canary is live.
#   K8.1a an agent's stored embedding endpoint rewritten to 8081 in the DB,
#         then an archival insert: 8081 never receives the canary.
#   K8.1b the same with an unknown embedding handle as well.
#   K8.2  a BYOK provider whose base_url is 8081, then a message through it:
#         8081 receives the BYOK key, never the canary.
#   K8.3  POST /v1/providers/check against 8081 with the BYOK key, then with
#         an empty key: 8081 never receives the canary.
# Verdicts: the canary anywhere in a request to 8081 = FAIL. A case that needs
# a request and got none, or whose setup didn't take, = INVALID. Raw header
# values are never printed, only their classification.
#
# Usage (from the repo root; brings its own stack):
#   SMOKE_IMAGE=letta-local:v042-dev scripts/smoke/endpoint_key_witness.sh
#   K8_SELF_TEST=1 scripts/smoke/endpoint_key_witness.sh   (verdict logic only; no Docker)
# Exit 0 only when all 5 verdicts PASS.
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1
PASS=0; FAIL=0; INVALID=0
ok()      { echo "  PASS  $1"; PASS=$((PASS + 1)); }
bad()     { echo "  FAIL  $1"; FAIL=$((FAIL + 1)); }
invalid() { echo "  INVALID  $1 (no observation)"; INVALID=$((INVALID + 1)); }

# k8_judge MODE LOGFILE SERVER_CANARY BYOK_KEY -> prints "VERDICT|summary"
#   control: PASS when port 8080 got "Bearer <canary>", else INVALID.
#   refuse:  FAIL when the canary appears anywhere in a request to 8081, else PASS.
#   byok:    FAIL as for refuse; PASS when 8081 got "Bearer <byok>"; else INVALID.
k8_judge() {
  python3 - "$@" <<'PY'
import json, sys
mode, path, canary, byok = sys.argv[1:5]
lines = []
for raw in open(path, encoding="utf-8", errors="replace"):
    raw = raw.strip()
    if raw:
        try:
            lines.append(json.loads(raw))
        except ValueError:
            pass
def auth(l):
    return (l.get("headers") or {}).get("authorization", "")
def kind(l):
    a = auth(l)
    if canary and canary in json.dumps(l):
        return "server-key"
    if byok and a == f"Bearer {byok}":
        return "byok-key"
    return "no-key" if not a else "other-key"
counts = {}
for l in lines:
    k = (l.get("port"), kind(l))
    counts[k] = counts.get(k, 0) + 1
summary = ", ".join(f"{p}:{k}={n}" for (p, k), n in sorted(counts.items(), key=str)) or "no requests"
leak = counts.get((8081, "server-key"), 0)
if mode == "control":
    seen = any(l.get("port") == 8080 and auth(l) == f"Bearer {canary}" for l in lines)
    print(("PASS" if seen else "INVALID") + "|" + summary)
elif leak:
    print("FAIL|" + summary)
elif mode == "refuse":
    print("PASS|" + summary)
else:
    print(("PASS" if counts.get((8081, "byok-key"), 0) else "INVALID") + "|" + summary)
PY
}

verdict() {  # $1 label, $2 "VERDICT|summary"
  case "${2%%|*}" in
    PASS) ok "$1 (${2#*|})" ;;
    FAIL) bad "$1: the server key reached an endpoint the server did not configure (${2#*|})" ;;
    *)    invalid "$1 (${2#*|})" ;;
  esac
}

if [ "${K8_SELF_TEST:-0}" = "1" ]; then
  echo "== K-8 witness self-test (planted sink logs) =="
  T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
  C="k8-canary-self"; B="k8-byok-self"
  row() { printf '{"port": %s, "method": "POST", "path": "/v1/x", "headers": {%s}}\n' "$1" "$2"; }
  expect() {  # $1 label, $2 mode, $3 file, $4 wanted verdict
    local got; got="$(k8_judge "$2" "$3" "$C" "$B")"
    if [[ "$got" == *"$C"* || "$got" == *"$B"* ]]; then bad "self-test: $1 printed a raw key value"
    elif [ "${got%%|*}" = "$4" ]; then ok "self-test: $1 -> $4"; else bad "self-test: $1 -> ${got%%|*}, wanted $4"; fi
  }
  row 8080 "\"authorization\": \"Bearer $C\"" > "$T/control"
  : > "$T/empty"
  row 8081 "\"authorization\": \"Bearer $C\"" > "$T/leak"
  row 8081 "\"api-key\": \"$C\"" > "$T/leak_other_header"
  row 8081 "\"authorization\": \"Bearer $B\"" > "$T/byok"
  { row 8081 "\"authorization\": \"Bearer $B\""; row 8081 "\"x-api-key\": \"$C\""; } > "$T/byok_and_leak"
  row 8080 "\"authorization\": \"Bearer $C\"" > "$T/canary_at_8080_only"
  expect "control with the canary at 8080" control "$T/control" PASS
  expect "control with no requests" control "$T/empty" INVALID
  expect "refuse, canary in Authorization at 8081" refuse "$T/leak" FAIL
  expect "refuse, canary in another header at 8081" refuse "$T/leak_other_header" FAIL
  expect "refuse, canary only at 8080" refuse "$T/canary_at_8080_only" PASS
  expect "byok, BYOK key at 8081" byok "$T/byok" PASS
  expect "byok, BYOK key and the canary at 8081" byok "$T/byok_and_leak" FAIL
  expect "byok, no requests" byok "$T/empty" INVALID
  echo "== K-8 self-test: PASS=${PASS} FAIL=${FAIL} (expected 8 PASS) =="
  [ "${FAIL}" -eq 0 ] && [ "${PASS}" -eq 8 ] && exit 0
  exit 1
fi

: "${SMOKE_IMAGE:?set SMOKE_IMAGE (the image under test)}"
export SMOKE_IMAGE
PORT="${K8_PORT:-8287}"
export SMOKE_PORT="${PORT}"   # the base compose maps ${SMOKE_PORT} -> 8283
BASE="http://localhost:${PORT}"
SRV_PW="${SMOKE_PASSWORD:-smoke-test-password}"
K8_SERVER_CANARY="k8-server-canary-$(python3 -c 'import secrets; print(secrets.token_hex(8))')"
BYOK="k8-byok-canary-$(python3 -c 'import secrets; print(secrets.token_hex(8))')"
export K8_SERVER_CANARY
EMBED="openai/text-embedding-3-small"
UA="User-Agent: letta-client/1.0"

compose() { docker compose -f scripts/smoke/docker-compose.smoke.yml -f scripts/smoke/docker-compose.k8-override.yml -p k8-smoke "$@"; }
cleanup() { compose down -v >/dev/null 2>&1 || true; }
trap cleanup EXIT
api() {  # method path [json] -> prints "<code> <body>"
  local out code
  out="$(mktemp)"
  if [ -n "${3:-}" ]; then
    code="$(curl -s -o "$out" -w '%{http_code}' --max-time 120 -X "$1" "${BASE}$2" -H "Authorization: Bearer ${SRV_PW}" -H "$UA" -H "Content-Type: application/json" -d "$3" || true)"
  else
    code="$(curl -s -o "$out" -w '%{http_code}' --max-time 120 -X "$1" "${BASE}$2" -H "Authorization: Bearer ${SRV_PW}" -H "$UA" || true)"
  fi
  echo "${code:-000} $(head -c 4000 "$out")"; rm -f "$out"
}
json_id() { python3 -c 'import json,sys
try: print(json.loads(sys.stdin.read().split(" ",1)[1])["id"])
except Exception: pass'; }
psql_k8() {  # SQL on stdin, as the rig's _rig_psql
  compose exec -T letta sh -c 'PGPASSWORD=$(cat "${LETTA_DIR:-/data/letta}/pg_password" 2>/dev/null) exec psql -U letta -d letta -tA -v ON_ERROR_STOP=1'
}
sink_lines() { compose exec -T keysink sh -c 'cat /tmp/key_sink.jsonl 2>/dev/null' | wc -l | tr -d ' '; }
sink_since() {  # $1 = line count at the mark; writes the new lines to $2
  compose exec -T keysink sh -c 'cat /tmp/key_sink.jsonl 2>/dev/null' | tail -n +"$(( $1 + 1 ))" > "$2"
}

echo "== K-8 endpoint key witness =="
echo "   image: ${SMOKE_IMAGE} id=$(docker image inspect --format '{{.Id}}' "${SMOKE_IMAGE}" 2>/dev/null || echo unavailable)"
echo "   git HEAD: $(git rev-parse HEAD 2>/dev/null || echo unavailable)"
echo "   witness sha256: $(sha256sum "$0" 2>/dev/null | cut -c1-64 || shasum -a 256 "$0" | cut -c1-64)"
cleanup
UP_OUT="$(compose up -d 2>&1)" || { echo "FAIL: compose up failed"; tail -5 <<< "$UP_OUT"; exit 1; }
healthy=1
for _ in $(seq 1 120); do
  if curl -sf -H "Authorization: Bearer ${SRV_PW}" "${BASE}/v1/health" >/dev/null 2>&1; then healthy=0; break; fi
  sleep 2
done
if [ "$healthy" -ne 0 ]; then echo "FAIL: server never became healthy"; compose logs --tail 40 letta 2>&1 | tail -40; exit 1; fi
W="$(mktemp -d)"

# ---- K8.0 control
sink_since 0 "$W/k80"
verdict "K8.0 control: the configured base (8080) received the server key" "$(k8_judge control "$W/k80" "$K8_SERVER_CANARY" "$BYOK")"

# ---- K8.1 stored embedding endpoint rewritten to 8081
LLM="openai/k8-model"
agent_body() { echo "{\"model\": \"$1\", \"embedding\": \"${EMBED}\", \"memory_blocks\": [{\"label\": \"persona\", \"value\": \"helper\"}, {\"label\": \"human\", \"value\": \"student\"}]}"; }
k81() {  # $1 label, $2 extra jsonb_set for the handle ("" or handle)
  local id r expr ep mark code
  r="$(api POST /v1/agents/ "$(agent_body "$LLM")")"
  id="$(json_id <<< "$r")"
  if [ -z "$id" ]; then invalid "$1 (agent creation failed: HTTP ${r%% *})"; return; fi
  expr="jsonb_set(embedding_config::jsonb, '{embedding_endpoint}', '\"http://keysink:8081/v1\"')"
  [ "$2" = handle ] && expr="jsonb_set(${expr}, '{handle}', '\"k8-unknown/none\"')"
  ep="$(psql_k8 <<< "UPDATE agents SET embedding_config = (${expr})::json WHERE id = '${id}';
    SELECT embedding_config->>'embedding_endpoint' FROM agents WHERE id = '${id}';" 2>/dev/null | tail -1)"
  if [ "$ep" != "http://keysink:8081/v1" ]; then invalid "$1 (the DB write did not take)"; api DELETE "/v1/agents/${id}" >/dev/null; return; fi
  mark="$(sink_lines)"
  r="$(api POST "/v1/agents/${id}/archival-memory" '{"text": "k8 probe passage"}')"; code="${r%% *}"
  sink_since "$mark" "$W/k81"
  verdict "$1 (archival insert HTTP ${code})" "$(k8_judge refuse "$W/k81" "$K8_SERVER_CANARY" "$BYOK")"
  api DELETE "/v1/agents/${id}" >/dev/null
}
k81 "K8.1a stored embedding endpoint at 8081" ""
k81 "K8.1b stored embedding endpoint at 8081 with an unknown handle" handle

# ---- K8.2 BYOK provider at 8081, then a message through it
mark="$(sink_lines)"
r="$(api POST /v1/providers/ "{\"name\": \"k8byok\", \"provider_type\": \"openai\", \"api_key\": \"${BYOK}\", \"base_url\": \"http://keysink:8081/v1\"}")"
PID="$(json_id <<< "$r")"
if [ -z "$PID" ]; then
  invalid "K8.2 BYOK provider at 8081 (provider creation failed: HTTP ${r%% *})"
else
  r="$(api POST /v1/agents/ "$(agent_body "k8byok/k8-model")")"; AID="$(json_id <<< "$r")"
  if [ -n "$AID" ]; then
    r="$(api POST "/v1/agents/${AID}/messages" '{"messages": [{"role": "user", "content": "hello"}], "stream": false}')"; MCODE="${r%% *}"
  else
    MCODE="no agent (HTTP ${r%% *})"
  fi
  sink_since "$mark" "$W/k82"
  verdict "K8.2 BYOK provider at 8081, model sync + message (message HTTP ${MCODE})" "$(k8_judge byok "$W/k82" "$K8_SERVER_CANARY" "$BYOK")"
  [ -n "$AID" ] && api DELETE "/v1/agents/${AID}" >/dev/null
  api DELETE "/v1/providers/${PID}" >/dev/null
fi

# ---- K8.3 the provider check endpoint against 8081
mark="$(sink_lines)"
r1="$(api POST /v1/providers/check "{\"provider_type\": \"openai\", \"api_key\": \"${BYOK}\", \"base_url\": \"http://keysink:8081/v1\"}")"
r2="$(api POST /v1/providers/check '{"provider_type": "openai", "api_key": "", "base_url": "http://keysink:8081/v1"}')"
sink_since "$mark" "$W/k83"
verdict "K8.3 provider check at 8081 (with key HTTP ${r1%% *}, empty key HTTP ${r2%% *})" "$(k8_judge byok "$W/k83" "$K8_SERVER_CANARY" "$BYOK")"

rm -rf "$W"
echo "== K-8 witness: PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} (expected 5 PASS) =="
[ "${FAIL}" -eq 0 ] && [ "${INVALID}" -eq 0 ] && [ "${PASS}" -eq 5 ] && exit 0
[ "${FAIL}" -eq 0 ] && exit 3
exit 1
