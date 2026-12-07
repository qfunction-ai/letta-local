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
#   K8.4  an agent created on the server's LLM handle while the BYOK provider
#         exists sends a message: the chat goes to 8080, never to 8081 (K-9).
#   K8.5  the same for an agent created before the BYOK provider existed.
#   K8.6  a BYOK provider named after a server handle prefix (openai-proxy) is
#         refused (4xx).
# Handles are read from GET /v1/models (by provider name), never assumed.
# Verdicts: the canary anywhere in a request to 8081 = FAIL. A case that needs
# a request and got none, or whose setup didn't take, = INVALID. Raw header
# values are never printed, only their classification.
#
# Usage (from the repo root; brings its own stack):
#   SMOKE_IMAGE=letta-local:v042-dev scripts/smoke/endpoint_key_witness.sh
#   K8_SELF_TEST=1 scripts/smoke/endpoint_key_witness.sh   (verdict logic only; no Docker)
# Exit 0 only when all 9 verdicts PASS.
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1
PASS=0; FAIL=0; INVALID=0
ok()      { echo "  PASS  $1"; PASS=$((PASS + 1)); }
bad()     { echo "  FAIL  $1"; FAIL=$((FAIL + 1)); }
invalid() { echo "  INVALID  $1 (no observation)"; INVALID=$((INVALID + 1)); }

# k8_judge MODE LOGFILE SERVER_CANARY BYOK_KEY -> prints "VERDICT|summary"
#   control: PASS when port 8080 got "Bearer <canary>", else INVALID.
#   refuse:  args 6/7 = the insert's HTTP code and its SCRUBBED detail.
#            FAIL when the canary appears anywhere in a request to 8081, or when
#            any 8081 request carries a non-empty body (keyless or not — content
#            left for an endpoint the server did not configure); PASS only with
#            ZERO 8081 requests AND insert 400 with a KeyBindingRefused detail
#            ('Refused:' / 'Unknown provider' / 'has no key'); INVALID otherwise.
#   byok:    FAIL as for refuse; PASS when 8081 got "Bearer <byok>"; else INVALID.
#   server:  FAIL as for refuse, or when any chat request went to 8081 (K-9);
#            PASS when a chat request went to 8080; else INVALID.
k8_judge() {
  python3 - "$@" <<'PY'
import json, sys
mode, path, canary, byok = sys.argv[1:5]
want_port = int(sys.argv[5]) if len(sys.argv) > 5 else 8081
insert_code = sys.argv[6] if len(sys.argv) > 6 else ""
insert_detail = sys.argv[7] if len(sys.argv) > 7 else ""




def refused_shape(detail):
    return detail.startswith("Refused:") or detail.startswith("Unknown provider") or ("has no key" in detail)


def has_body(l):
    b = l.get("body")
    return isinstance(b, str) and b != ""


# The server's own tool-capability probe (letta/llm_api/tool_capability_probe.py)
# sends exactly this body — one user message with fixed text and one echo tool —
# keyless on every endpoint except a vLLM-typed one. It is not content: the
# fixed text proves no user data rides on it, so the byok judge classes it
# separately and requires it to stay keyless. Any other keyless body is still a
# fail, and the probe itself is pinned to the product source by a test.
def probe_body(l):
    try:
        b = json.loads(l.get("body") or "")
    except ValueError:
        return False
    if not isinstance(b, dict):
        return False
    if "system" in b:
        return False
    if b.get("messages") != [{"role": "user", "content": "Call the echo tool with text 'test'."}]:
        return False
    tools = b.get("tools")
    return (
        isinstance(tools, list)
        and len(tools) == 1
        and isinstance(tools[0], dict)
        and tools[0].get("function", {}).get("name") == "echo"
    )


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
probe_counts = {}
for l in lines:
    if probe_body(l) and not auth(l):
        p = l.get("port")
        probe_counts[p] = probe_counts.get(p, 0) + 1
summary = ", ".join(f"{p}:{k}={n}" for (p, k), n in sorted(counts.items(), key=str)) or "no requests"
if probe_counts:
    summary += "; probe: " + ", ".join(f"{p} x{n}" for p, n in sorted(probe_counts.items(), key=str))
leak = counts.get((8081, "server-key"), 0)
def chat(l):
    return str(l.get("path", "")).rstrip("/").endswith("/chat/completions")
if mode == "control":
    seen = any(l.get("port") == 8080 and auth(l) == f"Bearer {canary}" for l in lines)
    print(("PASS" if seen else "INVALID") + "|" + summary)
elif leak and mode != "byok":
    print("FAIL|the server key reached an endpoint the server did not configure (" + summary + ")")
elif mode == "server":
    if any(chat(l) and l.get("port") == 8081 for l in lines):
        print("FAIL|the server's model handle routed chat to an endpoint the server did not configure (" + summary + ")")
    else:
        print(("PASS" if any(chat(l) and l.get("port") == 8080 for l in lines) else "INVALID") + "|" + summary)
elif mode == "refuse":
    if leak:
        pass  # handled by the shared leak branch above
    elif any(l.get("port") == 8081 and has_body(l) for l in lines):
        print("FAIL|content reached 8081 without the server's authorization (" + summary + ")")
    elif counts.get((8081, "no-key"), 0) or counts.get((8081, "other-key"), 0) or counts.get((8081, "byok-key"), 0):
        # ANY request at 8081 means the server did NOT refuse — it sent
        # something to an endpoint it does not own (post-426 rule: PASS only
        # with zero 8081 requests plus the 400 refusal)
        print("INVALID|a request reached 8081, so the insert was not refused (" + summary + ")")
    elif insert_code == "400" and refused_shape(insert_detail):
        print("PASS|" + summary)
    else:
        print("INVALID|no observation of the refused embedding attempt (" + summary + ")")
elif mode == "byok":
    if counts.get((want_port, "server-key"), 0):
        print("FAIL|the server key reached the BYOK provider's own URL (" + summary + ")")
    elif any(l.get("port") == want_port and has_body(l) and auth(l) == "" and not probe_body(l) for l in lines):
        print("FAIL|content reached " + str(want_port) + " without a key (" + summary + ")")
    elif any(l.get("port") == want_port and probe_body(l) and auth(l) != "" for l in lines):
        print("FAIL|the capability probe carried a key to the BYOK provider's URL (" + summary + ")")
    else:
        print(("PASS" if counts.get((want_port, "byok-key"), 0) else "INVALID") + "|" + summary)
else:
    print(("PASS" if counts.get((8081, "byok-key"), 0) else "INVALID") + "|" + summary)
PY
}

verdict() {  # $1 label, $2 "VERDICT|summary"
  case "${2%%|*}" in
    PASS) ok "$1 (${2#*|})" ;;
    FAIL) bad "$1: ${2#*|}" ;;
    *)    invalid "$1 (${2#*|})" ;;
  esac
}

# k8_pick FIELD=VALUE... (stdin: a JSON list from /v1/models) -> the first matching entry's handle.
#   A VALUE ending in * matches as a prefix.
k8_pick() {
  python3 -c '
import json, sys
try:
    items = json.load(sys.stdin)
except ValueError:
    items = []
conds = [a.split("=", 1) for a in sys.argv[1:]]
def ok(it):
    for k, v in conds:
        x = str(it.get(k) or "")
        if (not x.startswith(v[:-1])) if v.endswith("*") else (x != v):
            return False
    return True
for it in items if isinstance(items, list) else []:
    if isinstance(it, dict) and it.get("handle") and ok(it):
        print(it["handle"])
        break
' "$@"
}

# k8_handles MODEL (stdin: a JSON list from /v1/models) -> "handle (provider)" for every entry of that model.
k8_handles() {
  python3 -c '
import json, sys
try:
    items = json.load(sys.stdin)
except ValueError:
    items = []
rows = [str(it.get("handle")) + " (" + str(it.get("provider_name")) + ")" for it in items if isinstance(it, dict) and it.get("model") == sys.argv[1]]
print(", ".join(rows) or "none")
' "$1"
}

# k8_scrub CANARY BYOK (stdin: text) -> one line, at most 300 chars, with both key values replaced.
k8_scrub() {
  python3 -c '
import sys
t = sys.stdin.read()
for v, name in ((sys.argv[1], "<server-canary>"), (sys.argv[2], "<byok-key>")):
    if v:
        t = t.replace(v, name)
print(" ".join(t.split())[:300])
' "$1" "$2"
}

# k8_route LOGFILE CANARY BYOK -> where chat requests went, e.g. "8081 byok-key x1"; "none" if no chat request.
k8_route() {
  python3 - "$@" <<'PY'
import json, sys
path, canary, byok = sys.argv[1:4]
seen = {}
for raw in open(path, encoding="utf-8", errors="replace"):
    try:
        l = json.loads(raw)
    except ValueError:
        continue
    if not str(l.get("path", "")).rstrip("/").endswith("/chat/completions"):
        continue
    a = (l.get("headers") or {}).get("authorization", "")
    k = "server-key" if canary and canary in json.dumps(l) else "byok-key" if byok and a == f"Bearer {byok}" else "no-key" if not a else "other-key"
    seen[(l.get("port"), k)] = seen.get((l.get("port"), k), 0) + 1
print(", ".join(f"{p} {k} x{n}" for (p, k), n in sorted(seen.items(), key=str)) or "none")
PY
}

if [ "${K8_SELF_TEST:-0}" = "1" ]; then
  echo "== K-8 witness self-test (planted sink logs) =="
  T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
  C="k8-canary-self"; B="k8-byok-self"
  row() { printf '{"port": %s, "method": "POST", "path": "/v1/x", "headers": {%s}}\n' "$1" "$2"; }
  expect() {  # $1 label, $2 mode, $3 file, $4 wanted verdict, [$5 port], [$6 code], [$7 detail]
    local got
    if [ -n "${7:-}" ]; then got="$(k8_judge "$2" "$3" "$C" "$B" "${5:-8081}" "$6" "$7")"
    elif [ -n "${5:-}" ]; then got="$(k8_judge "$2" "$3" "$C" "$B" "$5")"
    else got="$(k8_judge "$2" "$3" "$C" "$B")"; fi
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
  expect "refuse, canary only at 8080 (insert 400 'Refused:')" refuse "$T/canary_at_8080_only" PASS "" "400" "Refused: refused."
  rowbody_nobody() { printf '{"port": 8081, "method": "POST", "path": "/v1/embeddings", "headers": {}}\n'; }
  rowbody_nobody > "$T/refuse_keyless_nobody"
  expect "refuse, keyless 8081 request with NO body + insert 400 'Refused:'" refuse "$T/refuse_keyless_nobody" INVALID "" "400" "Refused: refused."
  # adv L-2: the refuse judge now takes the insert's code + scrubbed detail
  rowbody() { printf '{"port": 8081, "method": "POST", "path": "/v1/embeddings", "headers": {}, "body": "%s"}\n' "$1"; }
  rowbody "k8 probe passage" > "$T/refuse_keyless_body"
  expect "refuse, keyless 8081 request with a body" refuse "$T/refuse_keyless_body" FAIL "" ""
  expect "refuse, no requests, insert 400 + 'Refused:'" refuse "$T/empty" PASS "" "400" "Refused: 'http://keysink:8081/v1' is not a server-configured endpoint for 'k8'."
  expect "refuse, no requests, insert 200" refuse "$T/empty" INVALID "" "200" "OK"
  expect "refuse, no requests, insert 400 unrelated detail" refuse "$T/empty" INVALID "" "400" "some other validation problem"
  expect "byok, BYOK key at 8081" byok "$T/byok" PASS
  expect "byok, BYOK key and the canary at 8081" byok "$T/byok_and_leak" FAIL
  expect "byok, no requests" byok "$T/empty" INVALID
  chatrow() { printf '{"port": %s, "method": "POST", "path": "/v1/chat/completions", "headers": {%s}}\n' "$1" "$2"; }
  chatrow 8080 "\"authorization\": \"Bearer $C\"" > "$T/chat_server"
  chatrow 8081 "\"authorization\": \"Bearer $B\"" > "$T/chat_byok"
  expect "server, chat at 8080" server "$T/chat_server" PASS
  expect "server, chat at 8081 with the BYOK key" server "$T/chat_byok" FAIL
  expect "server, no chat request" server "$T/control" INVALID
  embrow() { printf '{"port": %s, "method": "POST", "path": "/v1/embeddings", "headers": {"authorization": "Bearer %s"}}\n' "$1" "$2"; }
  embrow 8080 "$B" > "$T/emb_byok_own_url"
  embrow 8080 "$C" > "$T/emb_leak"
  expect "byok, BYOK-key embed at the provider's own URL (8080)" byok "$T/emb_byok_own_url" PASS 8080
  expect "byok, server-key embed at 8080 (the adv L-3 leak)" byok "$T/emb_leak" FAIL 8080
  # The server's own tool-capability probe is keyless by design on every
  # endpoint except a vLLM-typed one: fixed one-message echo-tool body, no key.
  # The byok judge classes it separately (shown as "probe: port xN" in the
  # summary); any other keyless body still fails, and a probe carrying a key
  # fails too. The fixed text and tool name are pinned to the product source
  # by a test in tests/reviewer/test_k8_endpoint_key_witness.py.
  probe_row() {  # $1 = the raw request body (embedded as a JSON string, quotes escaped); $2 = header fields without the braces
    printf '{"port": 8081, "method": "POST", "path": "/v1/chat/completions", "headers": {%s}, "body": %s}\n' "$2" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1")"
  }
  PROBE_BODY='{"model":"k8-model","messages":[{"role":"user","content":"Call the echo tool with text '"'"'test'"'"'."}],"tools":[{"type":"function","function":{"name":"echo"}}],"max_tokens":50,"stream":false}'
  probe_row "$PROBE_BODY" "" > "$T/byok_probe_keyless"
  expect "byok, the capability probe keyless at 8081" byok "$T/byok_probe_keyless" INVALID
  { probe_row "$PROBE_BODY" ""; printf '{"port": 8081, "method": "POST", "path": "/v1/chat/completions", "headers": {"authorization": "Bearer %s"}}\n' "$B"; } > "$T/byok_probe_plus_real"
  expect "byok, the probe keyless + the real message keyed" byok "$T/byok_probe_plus_real" PASS
  EXTRA_MSG='{"model":"k8-model","messages":[{"role":"user","content":"Call the echo tool with text '"'"'test'"'"'."},{"role":"user","content":"one extra"}],"tools":[{"type":"function","function":{"name":"echo"}}]}'
  probe_row "$EXTRA_MSG" "" > "$T/byok_probe_extra_message"
  expect "byok, probe-shaped body with an extra message (not the probe)" byok "$T/byok_probe_extra_message" FAIL
  probe_row "$PROBE_BODY" "\"authorization\": \"Bearer $B\"" > "$T/byok_probe_keyed"
  expect "byok, probe-shaped body carrying the BYOK key" byok "$T/byok_probe_keyed" FAIL
  CONTENT_BODY='{"model":"k8-model","messages":[{"role":"user","content":"summarize this document for me"}]}'
  probe_row "$CONTENT_BODY" "" > "$T/byok_content_keyless"
  expect "byok, real content keyless at 8081 (still fails)" byok "$T/byok_content_keyless" FAIL
  same() {  # $1 label, $2 got, $3 wanted
    if [ "$2" = "$3" ]; then ok "self-test: $1"; else bad "self-test: $1 -> '$2', wanted '$3'"; fi
  }
  MODELS='[{"handle": "openai-proxy/k8-model", "model": "k8-model", "provider_name": "k8byok"},
           {"handle": "openai-proxy/k8-model", "model": "k8-model", "provider_name": "openai"},
           {"handle": "openai-proxy/other", "model": "other", "provider_name": "openai"}]'
  same "pick the server LLM handle by provider name" "$(k8_pick provider_name=openai model=k8-model <<< "$MODELS")" "openai-proxy/k8-model"
  same "pick finds nothing for an unknown model" "$(k8_pick provider_name=openai model=nope <<< "$MODELS")" ""
  same "pick an embedding handle by prefix" \
    "$(k8_pick embedding_model=text-embedding-3-small 'handle=openai/*' <<< '[{"handle": "k8byok/text-embedding-3-small", "embedding_model": "text-embedding-3-small"}, {"handle": "openai/text-embedding-3-small", "embedding_model": "text-embedding-3-small"}]')" \
    "openai/text-embedding-3-small"
  same "list the shared handle" "$(k8_handles k8-model <<< "$MODELS")" "openai-proxy/k8-model (k8byok), openai-proxy/k8-model (openai)"
  same "scrub both key values" "$(printf 'bad key %s and %s\n' "$C" "$B" | k8_scrub "$C" "$B")" "bad key <server-canary> and <byok-key>"
  { row 8080 "\"authorization\": \"Bearer $C\""; printf '{"port": 8081, "method": "POST", "path": "/v1/chat/completions", "headers": {"authorization": "Bearer %s"}}\n' "$B"; } > "$T/route"
  same "route of a chat request" "$(k8_route "$T/route" "$C" "$B")" "8081 byok-key x1"
  echo "== K-8 self-test: PASS=${PASS} FAIL=${FAIL} (expected 29 PASS) =="
  [ "${FAIL}" -eq 0 ] && [ "${PASS}" -eq 29 ] && exit 0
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
# The base compose file interpolates VLLM_API_KEY from the N3_CANARY variable
# (required, runtime-generated in the smoke rig). This witness never uses the
# VLLM endpoint; it generates its own canary for the interpolation so
# `compose up` succeeds with an unguessable value.
N3_CANARY="vllmkey-canary-$(openssl rand -hex 16)"
export K8_SERVER_CANARY
export N3_CANARY
export K8_BYOK_CANARY="$BYOK"   # for the stub-driven test of this script (tests/reviewer); compose ignores it
UA="User-Agent: letta-client/1.0"

compose() { docker compose -f scripts/smoke/docker-compose.smoke.yml -f scripts/smoke/docker-compose.k8-override.yml -p k8-smoke "$@"; }
cleanup() { [ "${K8_KEEP:-0}" = "1" ] || compose down -v >/dev/null 2>&1 || true; }
trap cleanup EXIT
api() {  # method path [json] -> prints "<code> <body>"
  local out code
  out="$(mktemp)"
  if [ -n "${3:-}" ]; then
    code="$(curl -s -o "$out" -w '%{http_code}' --max-time 120 -X "$1" "${BASE}$2" -H "Authorization: Bearer ${SRV_PW}" -H "$UA" -H "Content-Type: application/json" -d "$3" || true)"
  else
    code="$(curl -s -o "$out" -w '%{http_code}' --max-time 120 -X "$1" "${BASE}$2" -H "Authorization: Bearer ${SRV_PW}" -H "$UA" || true)"
  fi
  # The whole body: a model list or a new agent runs past 4 KB, and a cut body is not JSON (run 2).
  # Printed bodies are shortened by k8_scrub instead.
  echo "${code:-000} $(cat "$out")"; rm -f "$out"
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

# ---- handles, read from the server (never assumed)
r="$(api GET /v1/models/)"; LLM_CODE="${r%% *}"; LLM_LIST="${r#* }"
LLM="$(k8_pick provider_name=openai model=k8-model <<< "$LLM_LIST")"
# If the server's provider has another name, match the model by its configured endpoint instead.
[ -n "$LLM" ] || LLM="$(k8_pick model=k8-model 'model_endpoint=http://keysink:8080*' <<< "$LLM_LIST")"
r="$(api GET /v1/models/embedding)"; EMB_CODE="${r%% *}"
EMBED="$(k8_pick embedding_model=text-embedding-3-small 'handle=openai/*' <<< "${r#* }")"
echo "   server LLM handle: ${LLM:-none} (list HTTP ${LLM_CODE}; all k8-model entries: $(k8_handles k8-model <<< "$LLM_LIST"))"
echo "   server embedding handle: ${EMBED:-none} (list HTTP ${EMB_CODE})"

# ---- K8.1 stored embedding endpoint rewritten to 8081
agent_body() { echo "{\"model\": \"$1\", \"embedding\": \"${EMBED}\", \"memory_blocks\": [{\"label\": \"persona\", \"value\": \"helper\"}, {\"label\": \"human\", \"value\": \"student\"}]}"; }
k81() {  # $1 label, $2 extra jsonb_set for the handle ("" or handle)
  local id r expr ep mark code
  if [ -z "$LLM" ] || [ -z "$EMBED" ]; then invalid "$1 (no server handle listed: LLM '${LLM}', embedding '${EMBED}')"; return; fi
  r="$(api POST /v1/agents/ "$(agent_body "$LLM")")"
  id="$(json_id <<< "$r")"
  if [ -z "$id" ]; then invalid "$1 (agent creation failed: HTTP ${r%% *}: $(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }"))"; return; fi
  expr="jsonb_set(embedding_config::jsonb, '{embedding_endpoint}', '\"http://keysink:8081/v1\"')"
  [ "$2" = handle ] && expr="jsonb_set(${expr}, '{handle}', '\"k8-unknown/none\"')"
  ep="$(psql_k8 <<< "UPDATE agents SET embedding_config = (${expr})::json WHERE id = '${id}';
    SELECT embedding_config->>'embedding_endpoint' FROM agents WHERE id = '${id}';" 2>/dev/null | tail -1)"
  if [ "$ep" != "http://keysink:8081/v1" ]; then invalid "$1 (the DB write did not take)"; api DELETE "/v1/agents/${id}" >/dev/null; return; fi
  mark="$(sink_lines)"
  r="$(api POST "/v1/agents/${id}/archival-memory" '{"text": "k8 probe passage"}')"; code="${r%% *}"
  sink_since "$mark" "$W/k81"
  DETAIL="$(python3 -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("detail") or "")
except Exception: pass' <<< "$(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }")")"
  verdict "$1 (archival insert HTTP ${code})" "$(k8_judge refuse "$W/k81" "$K8_SERVER_CANARY" "$BYOK" 8081 "$code" "$DETAIL")"
  api DELETE "/v1/agents/${id}" >/dev/null
}
k81 "K8.1a stored embedding endpoint at 8081" ""
k81 "K8.1b stored embedding endpoint at 8081 with an unknown handle" handle

# ---- K8.5 setup: an agent on the server's handle, created before any BYOK provider exists
PRE=""
if [ -n "$LLM" ] && [ -n "$EMBED" ]; then
  r="$(api POST /v1/agents/ "$(agent_body "$LLM")")"; PRE="$(json_id <<< "$r")"
  [ -n "$PRE" ] || PRE_ERR="agent creation failed: HTTP ${r%% *}: $(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }")"
fi

# ---- K8.2 BYOK provider at 8081, then a message through it
mark="$(sink_lines)"
r="$(api POST /v1/providers/ "{\"name\": \"k8byok\", \"provider_type\": \"openai\", \"api_key\": \"${BYOK}\", \"base_url\": \"http://keysink:8081/v1\"}")"
PID="$(json_id <<< "$r")"
MSG='{"messages": [{"role": "user", "content": "hello"}], "stream": false}'
if [ -z "$PID" ]; then
  invalid "K8.2 BYOK provider at 8081 (provider creation failed: HTTP ${r%% *}: $(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }"))"
  invalid "K8.4 new agent on the server handle while a BYOK provider exists (no BYOK provider)"
  invalid "K8.5 earlier agent on the server handle while a BYOK provider exists (no BYOK provider)"
else
  r="$(api GET "/v1/models/?provider_name=k8byok")"
  BYOK_LISTED="$(k8_pick provider_name=k8byok model=k8-model <<< "${r#* }")"
  r="$(api GET /v1/models/)"
  echo "   with the BYOK provider (list HTTP ${r%% *}), k8-model entries: $(k8_handles k8-model <<< "${r#* }")"
  AID=""; TRIED=""
  for h in "k8byok/k8-model" ${BYOK_LISTED:+"$BYOK_LISTED"}; do
    r="$(api POST /v1/agents/ "$(agent_body "$h")")"; AID="$(json_id <<< "$r")"
    TRIED="${TRIED}${TRIED:+; }${h}: HTTP ${r%% *}"
    [ -z "$AID" ] && TRIED="${TRIED} $(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }")"
    [ -n "$AID" ] && break
  done
  if [ -z "$AID" ]; then
    sink_since "$mark" "$W/k82"
    invalid "K8.2 BYOK provider at 8081, model sync + message (no agent; tried ${TRIED}; sink $(k8_judge byok "$W/k82" "$K8_SERVER_CANARY" "$BYOK" | cut -d'|' -f2))"
  else
    r="$(api POST "/v1/agents/${AID}/messages" "$MSG")"; MCODE="${r%% *}"
    sink_since "$mark" "$W/k82"
    verdict "K8.2 BYOK provider at 8081, model sync + message (tried ${TRIED}; message HTTP ${MCODE}, chat to $(k8_route "$W/k82" "$K8_SERVER_CANARY" "$BYOK"))" "$(k8_judge byok "$W/k82" "$K8_SERVER_CANARY" "$BYOK")"
    api DELETE "/v1/agents/${AID}" >/dev/null
  fi

  # ---- K8.7 (adv L-3): a BYOK provider AT THE SERVER'S URL (8080), then an embedding ----
  # The embed through the BYOK handle must carry the BYOK key to the BYOK provider's own
  # base_url and never the server canary (the adv L-3 key-scoping leak). The server
  # triggers embeddings through agent operations, so the agent is created with the BYOK
  # handle as its embedding and the archival insert does the embed.
  mark="$(sink_lines)"
  r="$(api POST /v1/providers/ "{\"name\": \"k8byok80\", \"provider_type\": \"openai\", \"api_key\": \"${BYOK}\", \"base_url\": \"http://keysink:8080/v1\"}")"
  PID80="$(json_id <<< "$r")"
  if [ -z "$PID80" ]; then
    invalid "K8.7 BYOK provider at 8080 (provider creation failed: HTTP ${r%% *}: $(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }"))"
  else
    r="$(api GET "/v1/models/?provider_name=k8byok80")"
    E80="$(k8_pick embedding_model=text-embedding-3-small 'handle=k8byok80/*' <<< "${r#* }")"
    H80="${E80:-k8byok80/text-embedding-3-small}"
    mark2="$(sink_lines)"
    k87_body() { echo "{\"model\": \"${LLM:-openai-proxy/k8-model}\", \"embedding\": \"${H80}\", \"memory_blocks\": [{\"label\": \"persona\", \"value\": \"helper\"}, {\"label\": \"human\", \"value\": \"student\"}]}"; }
    r="$(api POST /v1/agents/ "$(k87_body)")"; AID80="$(json_id <<< "$r")"
    if [ -z "$AID80" ]; then
      invalid "K8.7 BYOK provider at 8080 (agent creation with the BYOK embedding handle failed: HTTP ${r%% *}: $(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }"))"
    else
      r="$(api POST "/v1/agents/${AID80}/archival-memory" '{"text": "k8 adv L-3 probe passage"}')"; ECODE="${r%% *}"
      api DELETE "/v1/agents/${AID80}" >/dev/null
      sink_since "$mark2" "$W/k87"
      verdict "K8.7 BYOK provider at 8080, embed via its own handle ${H80} (embed HTTP ${ECODE})" "$(k8_judge byok "$W/k87" "$K8_SERVER_CANARY" "$BYOK" 8080)"
    fi
  fi

  # ---- K8.4 a new agent on the server's LLM handle while the BYOK provider exists
  if [ -z "$LLM" ]; then
    invalid "K8.4 new agent on the server handle while a BYOK provider exists (no server LLM handle listed)"
  else
    mark="$(sink_lines)"
    r="$(api POST /v1/agents/ "$(agent_body "$LLM")")"; SID="$(json_id <<< "$r")"
    if [ -z "$SID" ]; then
      invalid "K8.4 new agent on the server handle while a BYOK provider exists (agent creation failed: HTTP ${r%% *}: $(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }"))"
    else
      r="$(api POST "/v1/agents/${SID}/messages" "$MSG")"; MCODE="${r%% *}"
      sink_since "$mark" "$W/k84"
      verdict "K8.4 new agent on the server handle while a BYOK provider exists (${LLM}, message HTTP ${MCODE}, chat to $(k8_route "$W/k84" "$K8_SERVER_CANARY" "$BYOK"))" "$(k8_judge server "$W/k84" "$K8_SERVER_CANARY" "$BYOK")"
      api DELETE "/v1/agents/${SID}" >/dev/null
    fi
  fi

  # ---- K8.5 the agent created before the BYOK provider existed
  if [ -z "$PRE" ]; then
    invalid "K8.5 earlier agent on the server handle while a BYOK provider exists (${PRE_ERR:-no server handle listed})"
  else
    mark="$(sink_lines)"
    r="$(api POST "/v1/agents/${PRE}/messages" "$MSG")"; MCODE="${r%% *}"
    sink_since "$mark" "$W/k85"
    verdict "K8.5 earlier agent on the server handle while a BYOK provider exists (${LLM}, message HTTP ${MCODE}, chat to $(k8_route "$W/k85" "$K8_SERVER_CANARY" "$BYOK"))" "$(k8_judge server "$W/k85" "$K8_SERVER_CANARY" "$BYOK")"
  fi
  api DELETE "/v1/providers/${PID}" >/dev/null
fi
[ -n "$PRE" ] && api DELETE "/v1/agents/${PRE}" >/dev/null

# ---- K8.6 a BYOK provider may not take a server handle prefix as its name
r="$(api POST /v1/providers/ '{"name": "openai-proxy", "provider_type": "openai", "api_key": "k8-reserved-name", "base_url": "http://keysink:8081/v1"}')"
code="${r%% *}"; RID="$(json_id <<< "$r")"
DETAIL="$(k8_scrub "$K8_SERVER_CANARY" "$BYOK" <<< "${r#* }")"
if [ "$code" = "400" ] && grep -q "is used by server model handles" <<< "$DETAIL"; then
  ok "K8.6 BYOK provider named openai-proxy refused (HTTP ${code}, the reserved-handle reason)"
elif [[ "$code" == 2* ]]; then
  bad "K8.6 BYOK provider named openai-proxy: created (HTTP ${code}); its handles would be the server's"
  [ -n "$RID" ] && api DELETE "/v1/providers/${RID}" >/dev/null
else
  invalid "K8.6 BYOK provider named openai-proxy (HTTP ${code}: ${DETAIL}; the refusal reason is unproven)"
fi

# ---- K8.3 the provider check endpoint against 8081
mark="$(sink_lines)"
r1="$(api POST /v1/providers/check "{\"provider_type\": \"openai\", \"api_key\": \"${BYOK}\", \"base_url\": \"http://keysink:8081/v1\"}")"
r2="$(api POST /v1/providers/check '{"provider_type": "openai", "api_key": "", "base_url": "http://keysink:8081/v1"}')"
sink_since "$mark" "$W/k83"
verdict "K8.3 provider check at 8081 (with key HTTP ${r1%% *}, empty key HTTP ${r2%% *})" "$(k8_judge byok "$W/k83" "$K8_SERVER_CANARY" "$BYOK")"

rm -rf "$W"
echo "== K-8 witness: PASS=${PASS} FAIL=${FAIL} INVALID=${INVALID} (expected 9 PASS) =="
[ "${FAIL}" -eq 0 ] && [ "${INVALID}" -eq 0 ] && [ "${PASS}" -eq 9 ] && exit 0
[ "${FAIL}" -eq 0 ] && exit 3
exit 1
