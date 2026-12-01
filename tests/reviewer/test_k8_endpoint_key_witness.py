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
    assert "== K-8 self-test: PASS=8 FAIL=0 (expected 8 PASS) ==" in r.stdout
    assert _stub_log(tmp_path) == ""


def test_witness_refuses_without_image_before_docker(tmp_path):
    r = subprocess.run(["bash", str(WITNESS)], env=_env(tmp_path), cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    assert "SMOKE_IMAGE" in r.stderr
    assert _stub_log(tmp_path) == "", "the refusal ran docker or curl"


def test_witness_has_the_five_verdicts():
    text = WITNESS.read_text()
    for label in (
        "K8.0 control",
        "K8.1a stored embedding endpoint at 8081",
        "K8.1b stored embedding endpoint at 8081 with an unknown handle",
        "K8.2 BYOK provider at 8081",
        "K8.3 provider check at 8081",
    ):
        assert label in text, label
    assert "(expected 5 PASS)" in text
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
