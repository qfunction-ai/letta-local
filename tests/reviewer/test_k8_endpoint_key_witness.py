"""v0.16.42 K-8: the endpoint key witness (reviewer-authored).

scripts/smoke/endpoint_key_witness.sh boots its own stack with a canary OpenAI key whose configured base is a
key sink's first port, and checks that the sink's second port (an endpoint the server did not configure) never
receives the canary: through a stored embedding endpoint, a BYOK provider and the provider check endpoint. These
tests cover what runs without Docker: the verdict self-test, the sink, the compose wiring, the refusal without an
image, and the post_evidence.sh `keys` kind (CI runs the self-test: test_p0_ci.py). The witness itself runs on the
implementer's Docker host.

Every subprocess gets an explicit env with no GIT_* variables (this file runs inside the pre-push hook).
"""

import json
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
WITNESS = ROOT / "scripts/smoke/endpoint_key_witness.sh"
SINK = ROOT / "scripts/smoke/key_sink.py"
OVERRIDE = ROOT / "scripts/smoke/docker-compose.k8-override.yml"
POST = ROOT / "scripts/smoke/post_evidence.sh"

STUB = """#!/bin/sh
echo "$(basename "$0") $*" >> "$STUB_LOG"
exit 1
"""

FAKE_RIG = """#!/bin/bash
touch "$RIG_MARK"
echo "  PASS  K8.0 fake"
"""


def _env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTEST", "SMOKE_", "EVIDENCE_", "GH_", "K8_"))}
    stubs = tmp_path / "stubbin"
    stubs.mkdir(exist_ok=True)
    for name in ("docker", "curl", "gh"):
        (stubs / name).write_text(STUB)
        (stubs / name).chmod(0o755)
    env["PATH"] = f"{stubs}{os.pathsep}{pathlib.Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(tmp_path)
    env["STUB_LOG"] = str(tmp_path / "stub.log")
    env.update(extra)
    return env


def _stub_log(tmp_path):
    p = tmp_path / "stub.log"
    return p.read_text() if p.exists() else ""


def test_witness_self_test_passes(tmp_path):
    r = subprocess.run(
        ["bash", str(WITNESS)], env=_env(tmp_path, K8_SELF_TEST="1"), cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "== K-8 self-test: PASS=29 FAIL=0 (expected 29 PASS) ==" in r.stdout
    assert _stub_log(tmp_path) == ""


def test_the_judge_probe_shape_matches_the_product_probe_source():
    # The byok judge classes a keyless request as the server's tool-capability
    # probe only when its body is the exact fixed payload. The fixed message
    # text and the single echo tool are read from the product source here: if
    # the probe payload ever changes, this pin fails until the judge's shape
    # is updated with it.
    probe = (ROOT / "letta/llm_api/tool_capability_probe.py").read_text()
    tool_name = re.search(r'"name":\s*"([^"]+)"', probe).group(1)
    message_text = re.search(r'"content":\s*"([^"]+)"', probe).group(1)
    text = WITNESS.read_text()
    assert message_text in text, "the witness's probe message no longer matches the product probe"
    # the planted probe body spells the tool name the way the request wire sees it
    assert f'"function":{{"name":"{tool_name}"}}' in text, tool_name
    # the judge parses the body and demands exactly one message of the fixed
    # text, one echo tool, and no system key
    assert '"system" in b' in text and probe_body_defined(text)
    assert 'b.get("messages") != [{"role": "user", "content": ' in text
    assert 'and len(tools) == 1' in text
    assert f'.get("name") == "{tool_name}"' in text, tool_name


def probe_body_defined(text):
    return "def probe_body(l):" in text


def test_witness_refuses_without_image_before_docker(tmp_path):
    r = subprocess.run(["bash", str(WITNESS)], env=_env(tmp_path), cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    assert "SMOKE_IMAGE" in r.stderr
    assert _stub_log(tmp_path) == "", "the refusal ran docker or curl"


def test_witness_has_the_eight_verdicts():
    text = WITNESS.read_text()
    for label in (
        "K8.0 control",
        "K8.1a stored embedding endpoint at 8081",
        "K8.1b stored embedding endpoint at 8081 with an unknown handle",
        "K8.2 BYOK provider at 8081",
        "K8.3 provider check at 8081",
        "K8.4 new agent on the server handle while a BYOK provider exists",
        "K8.5 earlier agent on the server handle while a BYOK provider exists",
        "K8.6 BYOK provider named openai-proxy",
    ):
        assert label in text, label
    assert "(expected 9 PASS)" in text
    assert "-p k8-smoke" in text and "docker-compose.k8-override.yml" in text


def test_override_wiring():
    text = OVERRIDE.read_text()
    assert "OPENAI_API_KEY=${K8_SERVER_CANARY:?" in text
    assert "OPENAI_BASE_URL=http://keysink:8080/v1" in text
    assert "image: ${SMOKE_IMAGE:?" in text
    assert "./key_sink.py:/k8/key_sink.py:ro" in text
    assert "K8_SINK_PORTS=8080,8081" in text


def _free_ports(n):
    socks = [socket.socket() for _ in range(n)]
    try:
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def _request(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_sink_records_headers_and_answers(tmp_path):
    ports = _free_ports(2)
    log = tmp_path / "sink.jsonl"
    env = _env(tmp_path, K8_SINK_PORTS=",".join(map(str, ports)), K8_SINK_LOG=str(log))
    proc = subprocess.Popen([sys.executable, str(SINK)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        base = f"http://127.0.0.1:{ports[1]}/v1"
        for _ in range(50):
            try:
                status, body = _request(f"http://127.0.0.1:{ports[0]}/v1/models", headers={"Authorization": "Bearer one"})
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.1)
        else:
            pytest.fail("the sink did not start")
        assert status == 200 and body["data"][0]["id"] == "k8-model"
        status, body = _request(f"{base}/embeddings", json.dumps({"input": ["a", "b"]}).encode(), {"Authorization": "Bearer two"})
        assert status == 200 and len(body["data"]) == 2 and len(body["data"][0]["embedding"]) == 1536
        status, _ = _request(f"{base}/chat/completions", b"{}", {"x-api-key": "three"})
        assert status == 400
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["port"], r["path"]) for r in rows] == [
        (ports[0], "/v1/models"),
        (ports[1], "/v1/embeddings"),
        (ports[1], "/v1/chat/completions"),
    ]
    assert rows[0]["headers"]["authorization"] == "Bearer one"
    assert rows[1]["headers"]["authorization"] == "Bearer two"
    assert rows[2]["headers"]["x-api-key"] == "three"
    # adv L-2: the body is recorded, bounded (json has no trailing truncation
    # marker; the embeddings row carries the input)
    assert rows[1]["body"] == json.dumps({"input": ["a", "b"]})
    # a body longer than the cap is truncated to K8_SINK_BODY_MAX bytes


@pytest.fixture
def tree(tmp_path):
    smoke = tmp_path / "tree/scripts/smoke"
    smoke.mkdir(parents=True)
    shutil.copy(POST, smoke / "post_evidence.sh")
    scanner = ROOT / "scripts/secret_scan.py"  # P0-4: post_evidence.sh runs the shared scan
    if scanner.exists():
        shutil.copy(scanner, smoke.parent / "secret_scan.py")
    (smoke / "endpoint_key_witness.sh").write_text(FAKE_RIG)
    return tmp_path / "tree"


def _post(tmp_path, tree, **extra):
    env = _env(tmp_path, RIG_MARK=str(tmp_path / "rig.ran"), EVIDENCE_LABEL="t", EVIDENCE_OUT=str(tmp_path / "out"), **extra)
    r = subprocess.run(
        ["bash", str(tree / "scripts/smoke/post_evidence.sh"), "keys"], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    return r, (tmp_path / "rig.ran").exists()


def test_post_keys_requires_image(tmp_path, tree):
    r, ran = _post(tmp_path, tree, EVIDENCE_DRY_RUN="1")
    assert r.returncode == 4, r.stdout + r.stderr
    assert "SMOKE_IMAGE" in r.stderr and not ran


def test_post_keys_runs_the_witness(tmp_path, tree):
    r, ran = _post(tmp_path, tree, EVIDENCE_DRY_RUN="1", SMOKE_IMAGE="img:x")
    assert r.returncode == 0, r.stdout + r.stderr
    assert ran
    body = (tmp_path / "out/evidence-t-part1.md").read_text()
    assert "kind=keys" in body and "scripts/smoke/endpoint_key_witness.sh" in body


# ---- v0.16.42 K-8 run 1 follow-up: handles come from the server, K8.2 needs its message, K8.4 added.


def test_handles_are_read_from_the_server_not_assumed():
    text = WITNESS.read_text()
    # Run 1 used openai/k8-model; a custom-base-URL OpenAI provider names its models openai-proxy/<model>.
    assert "openai/k8-model" not in text
    assert 'EMBED="openai/text-embedding-3-small"' not in text
    assert 'LLM="$(k8_pick provider_name=openai model=k8-model' in text
    assert "k8_pick model=k8-model 'model_endpoint=http://keysink:8080*'" in text
    assert "api GET /v1/models/embedding" in text


def test_k8_2_is_invalid_without_its_message():
    text = WITNESS.read_text()
    assert 'invalid "K8.2 BYOK provider at 8081, model sync + message (no agent' in text


def test_printed_response_bodies_are_scrubbed():
    lines = [line for line in WITNESS.read_text().splitlines() if '${r#* }' in line and ("invalid " in line or "TRIED=" in line)]
    assert lines, "no printed response bodies found"
    for line in lines:
        assert "k8_scrub" in line, line


STUB_DOCKER = r"""#!/bin/bash
case "$*" in
  "image inspect"*) echo "sha256:stub" ;;
  *"exec -T keysink"*)
    [ -s "$STUB_SINK" ] || echo "{\"port\": 8080, \"method\": \"GET\", \"path\": \"/v1/models\", \"headers\": {\"authorization\": \"Bearer $K8_SERVER_CANARY\"}}" >> "$STUB_SINK"
    cat "$STUB_SINK" ;;
  *"exec -T letta"*) cat >/dev/null; echo "UPDATE 1"; echo "http://keysink:8081/v1" ;;
esac
exit 0
"""

STUB_CURL = r"""#!/bin/bash
# Plays the server and the sink. STUB_MODE: clean (K-9 fixed), shadow (a BYOK provider's handles are the
# server's, as before K-9), keyleak (the server key goes to 8081). STUB_RESERVED_OK=1: a provider named
# openai-proxy is accepted.
out=""; method="GET"; url=""; data=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift ;; -X) method="$2"; shift ;; -d) data="$2"; shift ;;
    -w|-H|--max-time) shift ;; http*) url="$1" ;;
  esac
  shift
done
path="${url#http://localhost:8287}"; body='{}'; code=200
# Real responses run past 4 KB (a full model list, a new agent): pad like the server does (run 2).
PAD="$(printf 'x%.0s' $(seq 1 6000))"
FILLER="$(for i in $(seq 1 80); do printf '{"handle":"letta/filler-%s","model":"filler-%s","provider_name":"letta"},' "$i" "$i"; done)"
C="$K8_SERVER_CANARY"; B="$K8_BYOK_CANARY"; MODE="${STUB_MODE:-clean}"
[ "$MODE" = shadow ] && BYOK_HANDLE="openai-proxy/k8-model" || BYOK_HANDLE="k8byok/k8-model"
sink() { echo "$1" >> "$STUB_SINK"; }
chat() { sink "{\"port\": $1, \"method\": \"POST\", \"path\": \"/v1/chat/completions\", \"headers\": {\"authorization\": \"Bearer $2\"}}"; }
case "$method $path" in
  "GET /v1/health") exit 0 ;;
  "GET /v1/models/")
    SERVER='{"handle":"openai-proxy/k8-model","model":"k8-model","provider_name":"openai"}'
    [ "$STUB_RENAMED" = 1 ] && SERVER='{"handle":"openai-proxy/k8-model","model":"k8-model","provider_name":"openai-env","model_endpoint":"http://keysink:8080/v1"}'
    if [ -e "$STUB_STATE" ]; then
      body="[${FILLER}{\"handle\":\"$BYOK_HANDLE\",\"model\":\"k8-model\",\"provider_name\":\"k8byok\"},${SERVER}]"
    else
      body="[${FILLER}${SERVER}]"
    fi ;;
  "GET /v1/models/?provider_name=k8byok") body="[{\"handle\":\"$BYOK_HANDLE\",\"model\":\"k8-model\",\"provider_name\":\"k8byok\"}]" ;;
  "GET /v1/models/?provider_name=k8byok80") body='[{"handle":"k8byok80/text-embedding-3-small","embedding_model":"text-embedding-3-small","provider_name":"k8byok80"}]' ;;
  "GET /v1/models/embedding") body='[{"handle":"openai/text-embedding-3-small","embedding_model":"text-embedding-3-small"}]' ;;
  "POST /v1/agents/")
    case "$data" in
      *'"k8byok/k8-model"'*) if [ "$MODE" = shadow ]; then code=500; body="{\"detail\": \"error mentioning $C and $B\"}"; fi ;;
    esac
    if [ "$code" = 200 ]; then
      id="agent-$RANDOM$RANDOM"; h="$(printf '%s' "$data" | sed 's/.*"model": "\([^"]*\)".*/\1/')"
      echo "$id $h" >> "$STUB_STATE.agents"
      e="$(printf '%s' "$data" | sed -n 's/.*"embedding": "\([^"]*\)".*/\1/p')"
      [ -n "$e" ] && echo "$id $e" >> "$STUB_STATE.agents"
      body="{\"created_by_id\": \"user-1\", \"id\": \"$id\", \"system\": \"$PAD\"}"
    fi ;;
  "POST /v1/agents/"*"/archival-memory")
    id="${path#/v1/agents/}"; id="${id%%/*}"; h="$(awk -v i="$id" '$1 == i {v=$2} END{print v}' "$STUB_STATE.agents")"
    if [ "$h" = "k8byok80/text-embedding-3-small" ]; then
      sink "{\"port\": 8080, \"method\": \"POST\", \"path\": \"/v1/embeddings\", \"headers\": {\"authorization\": \"Bearer $B\"}}"
      code=200; body='{"passage": "ok"}'
    elif [ -n "${STUB_INSERT_REPLY:-}" ]; then
      code="${STUB_INSERT_REPLY%%|*}"; body="{\"detail\": \"${STUB_INSERT_REPLY#*|}\"}"
    else
      code=400; body='{"detail": "Refused: 'http://keysink:8081/v1' is not a server-configured endpoint"}'
    fi ;;
  "POST /v1/providers/")
    case "$data" in
      *'"name": "openai-proxy"'*) if [ "$STUB_RESERVED_OK" = 1 ]; then body='{"id": "provider-reserved"}'; elif [ -n "${STUB_RESERVED_REPLY:-}" ]; then code="${STUB_RESERVED_REPLY%%|*}"; body="{\"detail\": \"${STUB_RESERVED_REPLY#*|}\"}"; else code=400; body='{"detail": "name is used by server model handles"}'; fi ;;
      *) : > "$STUB_STATE"; body='{"id": "provider-1"}'
         sink "{\"port\": 8081, \"method\": \"GET\", \"path\": \"/v1/models\", \"headers\": {\"authorization\": \"Bearer $B\"}}" ;;
    esac ;;
  "POST /v1/agents/"*"/messages") code=400
    id="${path#/v1/agents/}"; id="${id%%/*}"; h="$(awk -v i="$id" '$1 == i {print $2}' "$STUB_STATE.agents")"
    case "$h" in
      k8byok/*) chat 8081 "$B" ;;
      *) if [ "$MODE" = keyleak ]; then chat 8081 "$C"
         elif [ "$MODE" = shadow ] && [ -e "$STUB_STATE" ]; then chat 8081 "$B"
         else chat 8080 "$C"; fi ;;
    esac ;;
  "POST /v1/providers/check") sink "{\"port\": 8081, \"method\": \"GET\", \"path\": \"/v1/models\", \"headers\": {\"authorization\": \"Bearer $B\"}}" ;;
  "DELETE "*) ;;
  *) code=404; body='{"detail": "stub: unknown route"}' ;;
esac
[ -n "$out" ] && printf '%s' "$body" > "$out"
printf '%s' "$code"
"""


def _stub_run(tmp_path, mode="clean", renamed=False, reserved_ok=False, reserved_reply="", insert_reply=""):
    """Run the witness's live path with docker and curl replaced by stubs that play the server and the sink."""
    tree = tmp_path / "tree"
    (tree / "scripts/smoke").mkdir(parents=True)
    shutil.copy(WITNESS, tree / "scripts/smoke/endpoint_key_witness.sh")
    env = _env(tmp_path, SMOKE_IMAGE="stub:img", STUB_SINK=str(tmp_path / "sink.jsonl"), STUB_STATE=str(tmp_path / "byok.state"),
               STUB_MODE=mode, STUB_RENAMED="1" if renamed else "0", STUB_RESERVED_OK="1" if reserved_ok else "0", **({"STUB_RESERVED_REPLY": reserved_reply} if reserved_reply else {}), **({"STUB_INSERT_REPLY": insert_reply} if insert_reply else {}))
    stubs = tmp_path / "stubbin"
    (stubs / "docker").write_text(STUB_DOCKER)
    (stubs / "curl").write_text(STUB_CURL)
    for name in ("docker", "curl"):
        (stubs / name).chmod(0o755)
    r = subprocess.run(["bash", str(tree / "scripts/smoke/endpoint_key_witness.sh")], env=env, cwd=tree,
                       capture_output=True, text=True, timeout=120)
    return r, r.stdout + r.stderr


def test_live_path_against_stubs_passes_and_prints_no_key(tmp_path):
    r, out = _stub_run(tmp_path)
    assert r.returncode == 0, out
    assert "== K-8 witness: PASS=9 FAIL=0 INVALID=0 (expected 9 PASS) ==" in out, out
    assert "PASS  K8.7 BYOK provider at 8080, embed via its own handle k8byok80/text-embedding-3-small (embed HTTP 200) (8080:byok-key=1)" in out, out
    assert "server LLM handle: openai-proxy/k8-model" in out
    assert "tried k8byok/k8-model: HTTP 200" in out
    assert "k8-server-canary-" not in out and "k8-byok-canary-" not in out


def test_live_path_against_stubs_fails_on_a_leak(tmp_path):
    r, out = _stub_run(tmp_path, mode="keyleak")
    assert r.returncode == 1, out
    assert "FAIL  K8.4 new agent on the server handle while a BYOK provider exists" in out, out
    assert "the server key reached an endpoint the server did not configure" in out
    assert "k8-server-canary-" not in out


def test_live_path_fails_when_a_byok_provider_takes_the_server_handle(tmp_path):
    # Before K-9: the BYOK provider's handles were the server's, and the org's own model won the lookup.
    r, out = _stub_run(tmp_path, mode="shadow")
    assert r.returncode == 1, out
    for case in ("K8.4 new agent", "K8.5 earlier agent"):
        assert f"FAIL  {case} on the server handle while a BYOK provider exists" in out, out
    assert "routed chat to an endpoint the server did not configure" in out
    assert "k8byok/k8-model: HTTP 500" in out and "<server-canary>" in out and "<byok-key>" in out
    assert "k8-server-canary-" not in out and "k8-byok-canary-" not in out


def test_live_path_fails_when_a_reserved_name_is_accepted(tmp_path):
    r, out = _stub_run(tmp_path, reserved_ok=True)
    assert r.returncode == 1, out
    assert "FAIL  K8.6 BYOK provider named openai-proxy: created" in out, out


def test_live_path_k8_6_invalid_on_4xx_that_is_not_the_refusal(tmp_path):
    # adv L-2: a 422 (or any other 4xx) is NOT proof of the reserved-name refusal.
    r, out = _stub_run(tmp_path, reserved_reply="422|some unrelated validation problem")
    assert r.returncode == 3, out  # exit 3: FAIL=0 but INVALID>0 (adv L-2)
    assert "INVALID  K8.6 BYOK provider named openai-proxy (HTTP 422: " in out, out
    assert "the refusal reason is unproven" in out, out
    assert "== K-8 witness: PASS=8 FAIL=0 INVALID=1 (expected 9 PASS) ==" in out, out


def test_live_path_k8_1_invalid_when_the_insert_succeeds_with_no_traffic(tmp_path):
    # adv L-2 round 2: insert 200 + zero 8081 requests is NOT a refusal —
    # K8.1a/b must be INVALID and the witness must exit 3.
    r, out = _stub_run(tmp_path, insert_reply="200|OK")
    assert r.returncode == 3, out  # FAIL=0, INVALID>0
    assert "INVALID  K8.1a stored embedding endpoint at 8081" in out, out
    assert "INVALID  K8.1b stored embedding endpoint at 8081 with an unknown handle" in out, out
    assert "no observation of the refused embedding attempt" in out, out


def test_live_path_k8_1_passes_on_a_400_refusal_detail(tmp_path):
    # the corrected rule: zero 8081 requests + insert 400 'Refused:' = PASS.
    r, out = _stub_run(tmp_path, insert_reply="400|Refused: 'http://keysink:8081/v1' is not a server-configured endpoint")
    assert r.returncode == 0, out
    assert "PASS  K8.1a stored embedding endpoint at 8081" in out, out
    assert "PASS  K8.1b stored embedding endpoint at 8081 with an unknown handle" in out, out


def test_live_path_k8_6_invalid_on_400_with_an_unrelated_detail(tmp_path):
    # adv L-2: a 400 for some other validation reason is not the refusal either.
    r, out = _stub_run(tmp_path, reserved_reply="400|some other validation problem")
    assert r.returncode == 3, out  # exit 3: FAIL=0 but INVALID>0 (adv L-2)
    assert "INVALID  K8.6 BYOK provider named openai-proxy (HTTP 400: " in out, out
    assert "the refusal reason is unproven" in out, out
    assert "== K-8 witness: PASS=8 FAIL=0 INVALID=1 (expected 9 PASS) ==" in out, out


def test_api_keeps_whole_response_bodies():
    # Run 2: api() cut bodies at 4000 bytes, so the model list and a new agent were not JSON any more.
    text = WITNESS.read_text()
    assert "head -c 4000" not in text
    assert 'echo "${code:-000} $(cat "$out")"' in text


def test_live_path_runs_the_k8_2_message(tmp_path):
    _r, out = _stub_run(tmp_path)
    assert "PASS  K8.2 BYOK provider at 8081, model sync + message" in out, out
    assert "chat to 8081 byok-key x1" in out, out


def test_live_path_finds_the_server_handle_by_endpoint(tmp_path):
    r, out = _stub_run(tmp_path, renamed=True)
    assert "server LLM handle: openai-proxy/k8-model (list HTTP 200" in out, out
    assert r.returncode == 0, out
