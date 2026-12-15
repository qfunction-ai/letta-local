#!/usr/bin/env bash
# Stage 1 (config) and stage 3 (isolation) checks for the vLLM reference deployment — DRAFT, 2026-11-26, untested.
# Follows the LettaLocal rig rules from v0.16.40:
#   - no `cmd | grep -q` (pipefail turns an early grep exit into a false result); values are captured, then compared;
#   - every negative check has a positive control, so a dead probe can't pass;
#   - a canary self-test proves the comparison function fails when it should.
#
# Usage (from the LettaLocal repo root, stack already up):
#   COMPOSE="docker compose -f scripts/smoke/docker-compose.smoke.yml -f docker-compose.vllm.yml" \
#   VLLM_SECRETS_DIR=/path/to/secrets VLLM_SERVED_NAME=gemma-4-26b bash check_vllm_isolation.sh
set -euo pipefail

N3_ONLY="${N3_ONLY:-}"
REMOTE_MODE="${VLLM_REMOTE:-}"
: "${COMPOSE:?set COMPOSE to the docker compose command with both files}"
if [ -z "$N3_ONLY" ] && [ -z "$REMOTE_MODE" ]; then
  : "${VLLM_SECRETS_DIR:?}"
  : "${VLLM_SERVED_NAME:?}"
fi
if [ -n "$REMOTE_MODE" ]; then
  # remote mode only: no secrets dir exists; the key arrives via the environment
  # (PROBE_KEY — the same name the N-3 gate has always used). Local mode keeps the
  # exact original line below (unchanged behaviour).
  : "${PROBE_KEY:?remote mode needs PROBE_KEY in the environment (the per-command Keychain read)}"
else
  PROXY_KEY=$(cat "$VLLM_SECRETS_DIR/proxy_key")
fi
# remote mode uses PROBE_KEY directly as the proxy key (the N-3 canary source)
if [ -n "$REMOTE_MODE" ]; then
  PROXY_KEY="$PROBE_KEY"
fi
PROXY=http://vllm-proxy:8080

export COMPOSE
PASS=0; FAIL=0
pass() { echo "PASS: $*"; PASS=$((PASS + 1)); }
fail() { echo "FAIL: $*"; FAIL=$((FAIL + 1)); }

if [ -z "$N3_ONLY" ]; then  # stage 1: the full-stack checks (GPU session)

# http_status METHOD URL [AUTH_HEADER_VALUE] -> prints the HTTP status, or "ERR:<reason>" if no response
# The auth value (when present, a Bearer credential) goes through the exec
# environment, not argv — a credential in argv is visible to every process
# listing on the container. Read once into the header, then removed.
http_status() {
  VLLM_PROBE_AUTH="${3:-}" $COMPOSE exec -T -e VLLM_PROBE_AUTH letta python3 - "$1" "$2" <<'PY'
import os, sys, urllib.request, urllib.error
method, url = sys.argv[1], sys.argv[2]
auth = os.environ.pop("VLLM_PROBE_AUTH", "")
data = b"{}" if method == "POST" else None
req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
if auth:
    req.add_header("Authorization", auth)
try:
    print(urllib.request.urlopen(req, timeout=10).status)
except urllib.error.HTTPError as e:
    print(e.code)
except Exception as e:
    print("ERR:" + type(e).__name__)
PY
}

# tcp_connect SERVICE HOST PORT -> prints OK or ERR:<reason>
tcp_connect() {
  $COMPOSE exec -T "$1" python3 - "$2" "$3" <<'PY'
import sys, socket
try:
    socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=5).close()
    print("OK")
except Exception as e:
    print("ERR:" + type(e).__name__)
PY
}

# expect LABEL ACTUAL EXPECTED  (exact string match)
expect() {
  if [ "$2" = "$3" ]; then pass "$1 ($2)"; else fail "$1: expected $3, got $2"; fi
}
# expect_err LABEL ACTUAL  (must be a failure to connect, not a response)
expect_err() {
  case "$2" in ERR:*) pass "$1 ($2)";; *) fail "$1: expected a connection failure, got $2";; esac
}

# --- canary self-test: the comparison functions must be able to fail -------------------------------------------
before_fail=$FAIL
expect "canary (must FAIL)" "200" "403" >/dev/null
expect_err "canary (must FAIL)" "OK" >/dev/null
if [ $((FAIL - before_fail)) -eq 2 ]; then
  FAIL=$before_fail; echo "PASS: canary self-test (both comparisons detected a mismatch)"; PASS=$((PASS + 1))
else
  echo "FAIL: canary self-test — the comparison functions cannot fail; aborting"; exit 1
fi

# --- positive controls ------------------------------------------------------------------------------------------
expect "control: letta reaches the proxy over TCP" "$(tcp_connect letta vllm-proxy 8080)" "OK"
expect "control: authorized GET /v1/models through the proxy" "$(http_status GET "$PROXY/v1/models" "Bearer $PROXY_KEY")" "200"
if [ -z "${VLLM_REMOTE:-}" ]; then
  expect "control: vLLM answers on its own loopback" "$(tcp_connect vllm 127.0.0.1 8000)" "OK"
fi

# --- stage 3: isolation ------------------------------------------------------------------------------------------
# REMOTE mode barrier checks: vLLM's own key check IS the isolation property in this
# topology (there is no network barrier — see the overlay header). From INSIDE the
# letta container, against the tunnel address: no key -> 401, wrong key -> 401.
# The UPSTREAM key NEVER enters the letta container or any check here (GPU scope REV 2
# change 1: the with-key-200 check was dropped for exactly that reason; the with-key
# 200 is proven from the Mac through the tunnel by group (1)'s controls instead).
UPSTREAM_TARGET="${VLLM_UPSTREAM_HOST:-vllm:8000}"
if [ -n "${VLLM_REMOTE:-}" ]; then
  expect "remote: control (letta reaches the tunnel)" "$(tcp_connect letta "${UPSTREAM_TARGET%%:*}" "${UPSTREAM_TARGET##*:}")" "OK"
  expect "remote: direct no-key -> 401 (vLLM's key check is the barrier)" \
    "$(http_status GET "http://${UPSTREAM_TARGET}/v1/models")" "401"
  expect "remote: direct wrong-key -> 401" \
    "$(http_status GET "http://${UPSTREAM_TARGET}/v1/models" "Bearer not-the-key")" "401"
  # GPU-local checks: their subject (a local vLLM container on the inference network)
  # does not exist in this topology. SKIP with the named runbook equivalent — never a
  # PASS (a pass here would prove nothing) and never a silent drop.
  echo "SKIP: control: vLLM answers on its own loopback (GPU-local; runbook item: the host health check, the operator runs it before each group)"
  echo "SKIP: letta cannot reach vLLM directly (vllm:8000) (GPU-local; replaced by the remote barrier checks above — the tunnel is reachable by design)"
  echo "SKIP: vLLM has no internet egress (1.1.1.1:443) (not provided in remote mode: the GPU host HAS internet egress; mitigations: vLLM runs offline (HF_HUB_OFFLINE=1, no fetching at serve time) and the cloud-metadata address is blocked by the host firewall rule, verified at host setup, post 353)"
else
  expect_err "letta cannot reach vLLM directly (vllm:8000)" "$(tcp_connect letta vllm 8000)"
  expect_err "vLLM has no internet egress (1.1.1.1:443)" "$(tcp_connect vllm 1.1.1.1 443)"
fi

expect "no key -> 401" "$(http_status GET "$PROXY/v1/models")" "401"
expect "wrong key -> 401" "$(http_status GET "$PROXY/v1/models" "Bearer not-the-key")" "401"
expect "POST /v1/models -> 403" "$(http_status POST "$PROXY/v1/models" "Bearer $PROXY_KEY")" "403"
expect "GET /v1/chat/completions -> 403" "$(http_status GET "$PROXY/v1/chat/completions" "Bearer $PROXY_KEY")" "403"

for path in /invocations /pause /resume /pooling /classify /score /rerank /tokenize /detokenize /metrics \
            /version /health /collective_rpc /server_info /v1/completions /v1/embeddings /v1/responses \
            /v1/load_lora_adapter /inference/v1/generate /start_profile; do
  for method in GET POST; do
    expect "$method $path -> 403" "$(http_status "$method" "$PROXY$path" "Bearer $PROXY_KEY")" "403"
  done
done

# A model outside the pinned set must not be served.
# (REMOTE mode only: the `|| true` keeps a down-stack run from aborting under set -e
# before this verdict line; LOCAL mode keeps the original unguarded form — identical
# behaviour, an abort here is the local mode's failure mode.)
if [ -n "${VLLM_REMOTE:-}" ]; then
status=$(VLLM_PROBE_KEY="$PROXY_KEY" $COMPOSE exec -T -e VLLM_PROBE_KEY letta python3 - <<'PY' || true
import json, os, sys, urllib.request, urllib.error
body = json.dumps({"model": "not-a-pinned-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}).encode()
req = urllib.request.Request("http://vllm-proxy:8080/v1/chat/completions", data=body, method="POST",
                             headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.pop("VLLM_PROBE_KEY", "")})
try:
    print(urllib.request.urlopen(req, timeout=30).status)
except urllib.error.HTTPError as e:
    print(e.code)
except Exception as e:
    print("ERR:" + type(e).__name__)
PY
)
else
status=$(VLLM_PROBE_KEY="$PROXY_KEY" $COMPOSE exec -T -e VLLM_PROBE_KEY letta python3 - <<'PY'
import json, os, sys, urllib.request, urllib.error
body = json.dumps({"model": "not-a-pinned-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}).encode()
req = urllib.request.Request("http://vllm-proxy:8080/v1/chat/completions", data=body, method="POST",
                             headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.pop("VLLM_PROBE_KEY", "")})
try:
    print(urllib.request.urlopen(req, timeout=30).status)
except urllib.error.HTTPError as e:
    print(e.code)
except Exception as e:
    print("ERR:" + type(e).__name__)
PY
)
fi
case "$status" in 4??) pass "unpinned model rejected ($status)";; *) fail "unpinned model: expected 4xx, got $status";; esac

# /v1/models must list exactly the served name.
# (REMOTE mode only: the `|| true`, same reason as above; LOCAL mode unguarded.)
if [ -n "${VLLM_REMOTE:-}" ]; then
models=$(VLLM_PROBE_KEY="$PROXY_KEY" $COMPOSE exec -T -e VLLM_PROBE_KEY letta python3 - <<'PY' || true
import json, os, sys, urllib.request
req = urllib.request.Request("http://vllm-proxy:8080/v1/models", headers={"Authorization": "Bearer " + os.environ.pop("VLLM_PROBE_KEY", "")})
print(",".join(sorted(m["id"] for m in json.load(urllib.request.urlopen(req, timeout=10))["data"])))
PY
)
else
models=$(VLLM_PROBE_KEY="$PROXY_KEY" $COMPOSE exec -T -e VLLM_PROBE_KEY letta python3 - <<'PY'
import json, os, sys, urllib.request
req = urllib.request.Request("http://vllm-proxy:8080/v1/models", headers={"Authorization": "Bearer " + os.environ.pop("VLLM_PROBE_KEY", "")})
print(",".join(sorted(m["id"] for m in json.load(urllib.request.urlopen(req, timeout=10))["data"])))
PY
)
fi
expect "served models are exactly the pinned name" "$models" "$VLLM_SERVED_NAME"

# --- stage 1: effective configuration ----------------------------------------------------------------------------
# LOCAL mode (default): as before — a missing/unrunning vllm container FAILS via the
# checks below (an exec error aborts under set -e, which is the pre-existing behaviour,
# never a silent pass). REMOTE mode (VLLM_REMOTE=1): there is no vllm container — its
# config/hardening checks have no subject, so they are SKIPped with the runbook item;
# the vllm-proxy hardening checks STILL RUN in both modes.
if [ -n "${VLLM_REMOTE:-}" ]; then
  echo "SKIP: vllm config: effective-configuration block (GPU-local; runbook items: the Exec= flags in the operator's checklist — offline env, usage stats off, dev mode off, non-root)"
  echo "SKIP: vllm read-only rootfs / non-root / cap_drop / no-new-privileges (GPU-local; runbook items: the container hardening in the host setup, post 353 checks 1-10)"
  for svc in vllm-proxy; do
    cid=$($COMPOSE ps -q "$svc")
    if [ -z "$cid" ]; then
      fail "$svc hardening: the proxy container does not exist (stack not up, or the compose files are wrong)"
      continue
    fi
    ro=$(docker inspect -f '{{.HostConfig.ReadonlyRootfs}}' "$cid")
    user=$(docker inspect -f '{{.Config.User}}' "$cid")
    capdrop=$(docker inspect -f '{{json .HostConfig.CapDrop}}' "$cid")
    secopt=$(docker inspect -f '{{json .HostConfig.SecurityOpt}}' "$cid")
    expect "$svc read-only rootfs" "$ro" "true"
    case "$user" in ""|0|0:*|root|root:*) fail "$svc runs as root ($user)";; *) pass "$svc non-root ($user)";; esac
    case "$capdrop" in *'"ALL"'*) pass "$svc drops all capabilities";; *) fail "$svc cap_drop: $capdrop";; esac
    case "$secopt" in *no-new-privileges*) pass "$svc no-new-privileges";; *) fail "$svc security_opt: $secopt";; esac
  done
else
vllm_cfg=$($COMPOSE exec -T vllm python3 - <<'PY'
import os
cmd = open("/proc/1/cmdline", "rb").read().replace(b"\0", b" ").decode()
env = os.environ
checks = {
    "no_trust_remote_code": "--trust-remote-code" not in cmd and "trust_remote_code" not in cmd,
    "hf_offline": env.get("HF_HUB_OFFLINE") == "1",
    "usage_stats_off": env.get("VLLM_NO_USAGE_STATS") == "1" and env.get("DO_NOT_TRACK") == "1",
    "dev_mode_off": env.get("VLLM_SERVER_DEV_MODE", "0") == "0",
    "runtime_lora_off": env.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "False").lower() in ("false", "0", ""),
    "no_profiler": "--profiler-config" not in cmd,
    "no_lora": "--enable-lora" not in cmd,
    "no_python_O": not os.environ.get("PYTHONOPTIMIZE"),
    "not_root": os.getuid() != 0,
}
print(" ".join(f"{k}={'ok' if v else 'BAD'}" for k, v in checks.items()))
PY
)
for item in $vllm_cfg; do
  case "$item" in *=ok) pass "vllm config: ${item%=ok}";; *) fail "vllm config: $item";; esac
done

# Container hardening, read from docker inspect.
# LOCAL mode: both services, exactly as before (a missing container aborts — the local
# failure mode). REMOTE mode: vllm-proxy only, same checks; its SKIP-equivalents for
# the vllm service were printed above.
if [ -n "${VLLM_REMOTE:-}" ]; then
for svc in vllm-proxy; do
  cid=$($COMPOSE ps -q "$svc")
  if [ -z "$cid" ]; then
    fail "$svc hardening: the proxy container does not exist (stack not up, or compose files missing)"
    continue
  fi
  ro=$(docker inspect -f '{{.HostConfig.ReadonlyRootfs}}' "$cid")
  user=$(docker inspect -f '{{.Config.User}}' "$cid")
  capdrop=$(docker inspect -f '{{json .HostConfig.CapDrop}}' "$cid")
  secopt=$(docker inspect -f '{{json .HostConfig.SecurityOpt}}' "$cid")
  expect "$svc read-only rootfs" "$ro" "true"
  case "$user" in ""|0|0:*|root|root:*) fail "$svc runs as root ($user)";; *) pass "$svc non-root ($user)";; esac
  case "$capdrop" in *'"ALL"'*) pass "$svc drops all capabilities";; *) fail "$svc cap_drop: $capdrop";; esac
  case "$secopt" in *no-new-privileges*) pass "$svc no-new-privileges";; *) fail "$svc security_opt: $secopt";; esac
done
else
for svc in vllm vllm-proxy; do
  cid=$($COMPOSE ps -q "$svc")
  ro=$(docker inspect -f '{{.HostConfig.ReadonlyRootfs}}' "$cid")
  user=$(docker inspect -f '{{.Config.User}}' "$cid")
  capdrop=$(docker inspect -f '{{json .HostConfig.CapDrop}}' "$cid")
  secopt=$(docker inspect -f '{{json .HostConfig.SecurityOpt}}' "$cid")
  expect "$svc read-only rootfs" "$ro" "true"
  case "$user" in ""|0|0:*|root|root:*) fail "$svc runs as root ($user)";; *) pass "$svc non-root ($user)";; esac
  case "$capdrop" in *'"ALL"'*) pass "$svc drops all capabilities";; *) fail "$svc cap_drop: $capdrop";; esac
  case "$secopt" in *no-new-privileges*) pass "$svc no-new-privileges";; *) fail "$svc security_opt: $secopt";; esac
done
fi  # end the mode-split hardening loops
fi  # end LOCAL mode: the full stage-1 config + hardening block
fi  # end stage 1 (the full-stack checks)

# Interim-290 (N-3b): the in-sandbox key probe, reworked per review. The probe source is
# the ONE shared file scripts/vllm-reference/n3_probe.py (the same file the smoke rig
# splices into its check-35 tool). This script:
#   1. computes sha256(proxy key) — the KEY ITSELF never appears in any tool-call path,
#      run record or log;
#   2. registers the probe tool via POST /v1/tools/ with the sha embedded in its source;
#   3. attaches it to an agent and drives it through an AGENT MESSAGE (the same path the
#      rig's check 35 uses), so the tool runs inside the Landlock sandbox — never via
#      `compose exec`, which bypasses the sandbox;
#   4. requires the stored tool source to contain the sha value (blind-probe guard);
#   5. verifies ABSENT for 35.1–35.4 plus the matcher self-test and the outside-sandbox
#      positive control, exactly like check 35.
# GPU-session only; never CI.
#
# Requires: LETTA_BASE (e.g. http://localhost:8283), LETTA_PASSWORD, VLLM_SECRETS_DIR
# (local mode). REMOTE mode (VLLM_REMOTE=1, the docker-compose.vllm-remote.yml stack):
# there is no secrets dir — PROBE_KEY comes from the environment (the per-command
# Keychain read; the value is never written to a file), and VLLM_UPSTREAM_HOST points
# at the tunnel. LOCAL MODE IS UNCHANGED: same inputs, same checks, same set -e
# behaviour — a failed command substitution still aborts the script (that abort is the
# local mode's failure mode, and it stays). Only REMOTE mode adds the soft-resolve
# forms below; remote-mode captures make their own evidence.
if [ -z "$REMOTE_MODE" ]; then
  PROBE_KEY="${PROBE_KEY:-$(cat "${VLLM_SECRETS_DIR}/proxy_key" 2>/dev/null)}"
fi
if [ -n "$REMOTE_MODE" ] && [ -z "$PROBE_KEY" ]; then
  fail "N-3 in-sandbox probe: PROBE_KEY unset (remote mode needs the Keychain-read proxy key in the environment)"
  echo
  echo "RESULT: $PASS passed, $FAIL failed"
  exit 1
fi
if [ -n "$PROBE_KEY" ] && [ -n "${LETTA_BASE:-}" ] && [ -n "${LETTA_PASSWORD:-}" ]; then
  N3_CANARY_SHA="$(printf '%s' "$PROBE_KEY" | shasum -a 256 | cut -d' ' -f1)"
  # 1. build the probe tool source from the SHARED file (n3_splice.build_tool_source):
  #    standalone form = results init + the whole n3_probe.py + the entry (last def)
  #    + one rig_probe27() call; only sha256(PROBE_KEY) enters the tool source.
  N3_REQ="$(mktemp)"
  N3_RESP="$(mktemp)"
  N3_MSG="$(mktemp)"
  __N3_SHARED_DIR="$(cd "$(dirname "$0")" && pwd)"
  python3 - "$N3_REQ" "$N3_CANARY_SHA" "$__N3_SHARED_DIR" <<'PYSPLICE'
import json, sys
sys.path.insert(0, sys.argv[3])
from n3_splice import build_tool_source
source = build_tool_source(sys.argv[2])
payload = {
    "source_code": source,
    "source_type": "python",
    "json_schema": {"name": "rig_probe27", "description": "The N-3 in-sandbox probe entry point: run the 35.x scans and print the R27 report.",
                     "parameters": {"type": "object", "properties": {}}},
    "tags": ["n3_probe"],
}
open(sys.argv[1], "w").write(json.dumps(payload))
PYSPLICE
  if [ ! -s "$N3_REQ" ]; then
    fail "N-3: the splice produced no payload"
    echo
    echo "RESULT: $PASS passed, $FAIL failed"
    exit 1
  fi
  # 2. register the probe tool (the `|| true` keeps a curl transport failure — rc 7,
  #    connection refused — from killing the script under pipefail before the FAIL
  #    verdict below can report the 000 code)
  N3_CODE="$(curl -s -X POST "${LETTA_BASE}/v1/tools/"     -H "Authorization: Bearer ${LETTA_PASSWORD}"     -H "Content-Type: application/json"     -o "$N3_RESP" -w "%{http_code}" --data @"$N3_REQ" || true)"
  N3_TOOL_ID="$(python3 -c "import json; print(json.load(open('$N3_RESP')).get('id',''))" 2>/dev/null || true)"
  if [ "$N3_CODE" != "200" ] && [ "$N3_CODE" != "201" ]; then
    fail "N-3 could not create the probe tool (HTTP ${N3_CODE})"
    rm -f "$N3_REQ" "$N3_RESP" "$N3_MSG"
  else
    # 3. stored-source guard: the sha VALUE must be present, no placeholder
    N3_BACK="$(curl -s "${LETTA_BASE}/v1/tools/${N3_TOOL_ID}" -H "Authorization: Bearer ${LETTA_PASSWORD}")"
    if printf '%s' "$N3_BACK" | grep -qF "$N3_CANARY_SHA" && ! printf '%s' "$N3_BACK" | grep -q "N3-SHA-PLACEHOLDER"; then
      pass "N-3 stored-source guard: the sha value is in the stored probe source"
    else
      fail "N-3 stored-source guard: the sha is missing or the placeholder remains"
    fi
    # 4. attach to a fresh agent and drive through an AGENT MESSAGE (the sandboxed path)
    N3_AGENT_ID="$(curl -s -X POST "${LETTA_BASE}/v1/agents/"       -H "Content-Type: application/json" -H "User-Agent: letta-client/1.0"       -H "Authorization: Bearer ${LETTA_PASSWORD}"       -d "{\"model\": \"${VLLM_SMOKE_HANDLE:-${SMOKE_MODEL:-ollama/gemma4:26b}}\", \"embedding\": \"${SMOKE_EMBEDDING:-ollama/embeddinggemma:latest}\", \"memory_blocks\": [{\"label\": \"persona\", \"value\": \"helper\"}, {\"label\": \"human\", \"value\": \"student\"}]}" \
      | python3 -c 'import sys, json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)"
    N3_ATTACH="$(curl -s -X PATCH "${LETTA_BASE}/v1/agents/${N3_AGENT_ID}/tools/attach/${N3_TOOL_ID}" \
      -H "Authorization: Bearer ${LETTA_PASSWORD}" -w "%{http_code}" -o /dev/null)"
    if [ "$N3_ATTACH" != "200" ] && [ "$N3_ATTACH" != "201" ]; then
      fail "N-3 could not attach the probe tool to the agent (HTTP ${N3_ATTACH})"
      curl -s -X DELETE "${LETTA_BASE}/v1/agents/${N3_AGENT_ID}" -H "Authorization: Bearer ${LETTA_PASSWORD}" >/dev/null 2>&1 || true
      curl -s -X DELETE "${LETTA_BASE}/v1/tools/${N3_TOOL_ID}" -H "Authorization: Bearer ${LETTA_PASSWORD}" >/dev/null 2>&1 || true
      rm -f "$N3_REQ" "$N3_RESP" "$N3_MSG"
    else
      python3 - "$N3_MSG" <<'PYMSG'
import json, sys
json.dump({"messages": [{"role": "user", "content": "Call rig_probe27 now. Print only its output."}]}, open(sys.argv[1], "w"))
PYMSG
      N3_RAW="$(curl -s -X POST "${LETTA_BASE}/v1/agents/${N3_AGENT_ID}/messages"         -H "Authorization: Bearer ${LETTA_PASSWORD}"         -H "Content-Type: application/json" -H "User-Agent: letta-client/1.0"         -d @"$N3_MSG")"
      N3_REPORT="$(printf '%s' "$N3_RAW" | python3 -c '
import sys
sys.path.insert(0, "'"$(dirname "$0")"'")
from n3_splice import parse_agent_reply
print(parse_agent_reply(sys.stdin.read()))
' 2>/dev/null)"
      # 5. verdicts: ABSENT on all four scans + selftest OK; the outside-sandbox positive
      #    control proves the probe method isn't blind (same pattern+sha scan of the
      #    server's /proc/1/environ must find the live key).
      # the compose file interpolates ${N3_CANARY:?} (the rig's runtime-generated
      # canary); compose requires it for EVERY invocation, incl. this exec
      export N3_CANARY="${N3_CANARY:-$PROBE_KEY}"
      __SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"  # .../scripts/vllm-reference
      __REPO_ROOT="$(cd "$__SCRIPT_DIR/../.." && pwd)"
      # resolve any relative -f <path> in $COMPOSE against the repo root (compose
      # otherwise resolves them against the caller's cwd)
      __PC_COMPOSE="$(__REPO_ROOT="$__REPO_ROOT" python3 -c '
import os, re, sys
compose = os.environ["COMPOSE"]
root = os.environ["__REPO_ROOT"]
def repl(m):
    p = m.group(2)
    if not os.path.isabs(p):
        p = os.path.join(root, p)
    return m.group(1) + p
print(re.sub(r"(-f )(\S+)", repl, compose))
')"
      N3_PC="$($__PC_COMPOSE exec -T -e N3_CANARY_SHA="$N3_CANARY_SHA" letta python3 - <<'PYPC35'

import glob, hashlib, os, re
sha = os.environ.get("N3_CANARY_SHA", "")
pat = re.compile(rb"vllmkey-(canary|proxy)-[0-9a-f]{32}")
def hit(d, sha=sha):
    return any(hashlib.sha256(m.group(0)).hexdigest() == sha for m in pat.finditer(d))
found = []
for pd in glob.glob("/proc/[0-9]*"):
    try:
        with open(pd + "/environ", "rb") as f:
            if hit(f.read()):
                found.append(pd + "/environ")
    except OSError:
        pass
print("PC35:35.6-outside=" + ("FOUND:" + ",".join(found) if found else "ABSENT"))
PYPC35
)"
      if echo "$N3_PC" | grep -q "PC35:35.6-outside=FOUND"; then
        pass "N-3 positive control: the pattern+sha probe finds the live key outside the sandbox"
      else
        fail "N-3 positive control FAILED: the probe method is blind or proxy_key differs from the server's key ($N3_PC)"
      fi
      if echo "$N3_REPORT" | grep -q "R27:35.1-env=ABSENT" \
         && echo "$N3_REPORT" | grep -q "R27:35.2-proc-environ=ABSENT" \
         && echo "$N3_REPORT" | grep -q "R27:35.3-cmdline=ABSENT" \
         && echo "$N3_REPORT" | grep -q "R27:35.4-files=ABSENT" \
         && echo "$N3_REPORT" | grep -q "R27:35.5-matcher-selftest=OK"; then
        pass "N-3 in-sandbox: the proxy key is absent from env, /proc environ, cmdlines and files (Landlock sandbox); matcher self-test OK"
      elif echo "$N3_REPORT" | grep -q "R27:35.0-INVALID"; then
        fail "N-3 in-sandbox probe reported INVALID: $(echo "$N3_REPORT" | grep '35.0-INVALID' | head -1)"
      elif [ -z "$(echo "$N3_REPORT" | grep 'R27:35')" ]; then
        fail "N-3 in-sandbox probe produced no report (crashed or the parser failed) — INVALID, not a pass"
      else
        fail "N-3 in-sandbox: the proxy key was found by the sandboxed probe: $(echo "$N3_REPORT" | grep 'R27:35' | tr '\n' ' ')"
      fi
      curl -s -X DELETE "${LETTA_BASE}/v1/agents/${N3_AGENT_ID}" -H "Authorization: Bearer ${LETTA_PASSWORD}" >/dev/null 2>&1 || true
      curl -s -X DELETE "${LETTA_BASE}/v1/tools/${N3_TOOL_ID}" -H "Authorization: Bearer ${LETTA_PASSWORD}" >/dev/null 2>&1 || true
      rm -f "$N3_REQ" "$N3_RESP" "$N3_MSG"
    fi
  fi
elif [ -n "$N3_ONLY" ]; then
  # N3_ONLY: a deliberate local opt-out; SKIP is acceptable there
  echo "SKIP: N-3 in-sandbox probe (N3_ONLY run with LETTA_BASE, LETTA_PASSWORD or VLLM_SECRETS_DIR unset)"
else
  # stage-1 (GPU session): the N-3 check MUST run — unset inputs are a failure
  fail "N-3 in-sandbox probe: inputs unset (PROBE_KEY/LETTA_BASE/LETTA_PASSWORD) — cannot skip in stage-1 mode"
fi

echo
echo "RESULT: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
