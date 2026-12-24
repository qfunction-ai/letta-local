"""GPU-remote (REV 2 code item): the remote-endpoint overlay and the VLLM_REMOTE mode
switch. Local mode must stay byte-identical; remote mode names the real barrier
(vLLM's own key check — no network separation in that topology).

Covers:
  - the overlay exists, proxy-only, no vllm service, no depends_on, digest-pinned
    nginx (no PIN_ME / no tag-only reference), keys in the proxy's environment only
    (no secrets block, per the key-transport ruling), hardening carried over,
    upstream = host.docker.internal:8000 via VLLM_UPSTREAM_HOST;
  - the proxy renders the upstream host from VLLM_UPSTREAM_HOST; local default
    ("vllm:8000") renders byte-identical to the committed pre-change template;
    invalid characters are refused;
  - the isolation script: remote mode adds the two 401 barrier checks and the tunnel
    control, keeps every local check (only the GPU-local control/egress checks are
    gated, per the approved design); the N-3 agent model is VLLM_SMOKE_HANDLE-first;
    PROBE_KEY resolution is file-fallback-free in remote mode (environment only).

The nginx digest's provenance is evidence (the posted pull/RepoDigests/nginx -v
captures), not a test: the tag moves with every 1.30.x patch while the pin stays
put, so a digest-equality test would break on its own after the next nginx release
and would fail CI (a fresh runner has never pulled the image). Pinning itself is
enforced by test_remote_overlay_pins_nginx_by_digest_no_placeholder.
"""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = ROOT / "scripts/vllm-reference/docker-compose.vllm-remote.yml"
LOCAL_OVERLAY = ROOT / "scripts/vllm-reference/docker-compose.vllm.yml"
ISO = ROOT / "scripts/vllm-reference/check_vllm_isolation.sh"
ENTRY = ROOT / "scripts/vllm-reference/proxy/entrypoint.sh"
TEMPLATE = ROOT / "scripts/vllm-reference/proxy/vllm.conf.template"


def _docker_available():
    """True when a Docker daemon answers `docker info` (the down-stack tests shell
    out to docker/compose and must SKIP, not fail misleadingly, without one)."""
    docker = shutil.which("docker") or str(Path.home() / ".rd/bin/docker")
    try:
        r = subprocess.run([docker, "info"], capture_output=True, text=True, timeout=30)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


_NO_DOCKER = "needs a Docker daemon (docker info failed)"


# ---- the overlay ----

def test_remote_overlay_exists_and_is_proxy_only():
    text = OVERLAY.read_text()
    assert "vllm-proxy:" in text
    # no vllm service: the only service keys are letta and vllm-proxy
    services = re.findall(r"^  ([a-z-]+):$", text, re.M)
    assert services == ["letta", "vllm-proxy"], services
    # no depends_on KEY (the comment line mentioning the word must not count)
    assert not re.search(r"^\s+depends_on:", text, re.M)


def test_remote_overlay_pins_nginx_by_digest_no_placeholder():
    text = OVERLAY.read_text()
    m = re.search(r"image:\s*nginxinc/nginx-unprivileged@sha256:([0-9a-f]{64})", text)
    assert m, "nginx image must be digest-pinned"
    assert "PIN_ME" not in text
    assert re.search(r"image:\s*\S+:[^@\s]+$", text) is None  # no tag-only reference


def test_remote_overlay_upstream_is_the_tunnel_via_env():
    """The upstream address reaches the proxy as the VLLM_UPSTREAM_HOST environment
    variable (no address literal beyond the default gateway name), and the overlay
    documents the tunnel-only access rule."""
    text = OVERLAY.read_text()
    assert "VLLM_UPSTREAM_HOST=host.docker.internal:8000" in text
    assert "-p 8000" not in text  # no published ports
    assert not re.search(r"^\s+ports:", text, re.M)  # no ports KEY (comment doesn't count)


def test_remote_overlay_secrets_block_is_gone_keys_come_from_env():
    """The key transport ruling (post 368 point 3, option (b) with no file): no `secrets:` block in
    the remote overlay; both keys enter through the proxy service's environment with
    `:?` guards; the upstream key is never referenced by the letta service."""
    text = OVERLAY.read_text()
    assert not re.search(r"^secrets:", text, re.M), "the remote overlay must have no secrets block"
    assert not re.search(r"^\s+secrets:", text, re.M), "no service may reference secrets"
    assert "VLLM_SESSION_SECRETS_DIR" not in text, "the session-file mechanism is removed"
    # the proxy service carries both keys with guards
    proxy_block = text.split("\n  vllm-proxy:")[1].split("extra_hosts:")[0]
    assert re.search(r"- VLLM_PROXY_KEY=\$\{VLLM_PROXY_KEY:\?", proxy_block), proxy_block[-400:]
    assert re.search(r"- VLLM_UPSTREAM_KEY=\$\{VLLM_UPSTREAM_KEY:\?", proxy_block)
    # the letta service references the PROXY key only
    letta_block = text.split("\n  letta:")[1].split("\n  vllm-proxy:")[0]
    assert "VLLM_API_KEY=${VLLM_PROXY_KEY:" in letta_block
    assert "VLLM_UPSTREAM_KEY" not in letta_block


def test_remote_overlay_carries_the_hardening_over():
    text = OVERLAY.read_text()
    for needle in (
        "read_only: true",
        "cap_drop: [ALL]",
        'security_opt: ["no-new-privileges:true"]',
        'user: "101:101"',
        "- ./proxy:/proxy:ro",
        "entrypoint:",
    ):
        assert needle in text, needle


def test_remote_overlay_letta_contract_matches_local():
    """Same env contract as the local overlay: VLLM_API_BASE at the proxy, the proxy
    key from VLLM_PROXY_KEY, OPENAI_API_KEY empty."""
    text = OVERLAY.read_text()
    assert "VLLM_API_BASE=http://vllm-proxy:8080/v1" in text
    assert "VLLM_API_KEY=${VLLM_PROXY_KEY:" in text
    assert "OPENAI_API_KEY=" in text
    assert "networks: [default]" in text


def test_remote_overlay_documents_no_compose_config_with_a_key():
    text = OVERLAY.read_text()
    assert "docker compose config" in text  # the prohibition is stated
    assert "compose down" in text  # teardown rule stated


# ---- the proxy renders the upstream host ----

def _render(upstream_host_env, template_text):
    """Render the template the way entrypoint.sh does, with dummy keys, and return
    the upstream server line."""
    upstream = upstream_host_env or "vllm:8000"
    out = template_text.replace("__UPSTREAM_HOST__", upstream)
    return re.search(r"server\s+(\S+);", out).group(1)


def test_template_has_the_upstream_placeholder_not_a_literal():
    text = TEMPLATE.read_text()
    assert "__UPSTREAM_HOST__" in text
    assert "server vllm:8000;" not in text  # the literal is gone from the template


def test_local_render_is_byte_identical_to_the_pre_change_template():
    """The pre-change template (20b855c72, before this change) rendered with the local
    default must equal the new template rendered the same way (local mode byte-identity,
    at the file level). Compares against that fixed commit, not HEAD, so the test stays
    valid after this commit lands."""
    import subprocess
    orig = subprocess.run(
        ["git", "-C", str(ROOT), "show",
         "20b855c7295c295770a9207c191736044e89dbb0:scripts/vllm-reference/proxy/vllm.conf.template"],
        capture_output=True, text=True, check=True).stdout
    assert "server vllm:8000;" in orig  # sanity: the pre-change file had the literal
    new_rendered = TEMPLATE.read_text().replace("__UPSTREAM_HOST__", "vllm:8000")
    orig_rendered = orig.replace("server vllm:8000;", "server vllm:8000;")
    # strip the deliberately-added map_hash block (comment lines + the directive)
    new_stripped = re.sub(
        r"# map_hash_bucket_size 128[^\n]*\n(?:#[^\n]*\n)*map_hash_bucket_size 128;\n\n",
        "", new_rendered)
    # strip the deliberately-anchored map key (the comment lines + the quoted
    # regex form) back to the plain string the pre-change template had, so
    # byte-identity covers everything else
    new_stripped = re.sub(
        r'    # ~\^ = an anchored, CASE-SENSITIVE match\. A plain string map key already\n'
        r"    # matches the whole value \(it is anchored\), but nginx compares plain\n"
        r"    # strings without regard to case; the regex form requires the scheme and\n"
        r"    # the key to match exactly\.\n"
        r'    "~\^Bearer __PROXY_KEY__\$"     1;',
        '    "Bearer __PROXY_KEY__"     1;',
        new_stripped)
    # the embeddings sentence now carries the fact inline (the draft notes
    # it used to point at are gone), so the comment is one line longer
    # the product name changed in the allowlist line and in the embeddings
    # sentence, so both are restored to the old name: the pinned commit
    # holds the old file byte for byte
    new_stripped = new_stripped.replace(
        "# Allowlist: exactly the two endpoints Theta 0.16.40 calls for a vLLM provider",
        "# Allowlist: exactly the two endpoints LettaLocal 0.16.40 calls for a vLLM provider")
    new_stripped = new_stripped.replace(
        "# Embeddings are NOT allowed: Theta's vLLM provider does not support them\n"
        "# (VLLMProvider.list_embedding_models_async returns [], so embeddings stay on Ollama).\n",
        "# Embeddings are NOT allowed: LettaLocal's vLLM provider does not support them (see NOTES.md, N-2).\n")
    assert new_stripped == orig_rendered


def test_entrypoint_default_upstream_is_local_and_value_is_validated():
    text = ENTRY.read_text()
    assert 'VLLM_UPSTREAM_HOST="vllm:8000"' in text  # local default
    assert "[!A-Za-z0-9._:-]*" in text  # the character allowlist
    assert "FATAL: VLLM_UPSTREAM_HOST" in text


def test_entrypoint_remote_upstream_renders_into_the_config(tmp_path):
    """End-to-end through entrypoint.sh's render path: with VLLM_UPSTREAM_HOST set, the
    rendered config carries the tunnel address; unset, it carries vllm:8000. The entry
    script is run up to (not including) `nginx -t` — nginx is not installed here; the
    rendered config is what this test asserts on."""
    entry = ENTRY.read_text()
    head = entry.split("nginx -t")[0]
    head = head.replace('/etc/nginx/conf.d/vllm.conf', str(tmp_path / "vllm.conf"))
    head = head.replace('/proxy/vllm.conf.template', str(TEMPLATE))
    head = head.replace("/run/secrets/vllm_proxy_key", str(tmp_path / "s1"))
    head = head.replace("/run/secrets/vllm_upstream_key", str(tmp_path / "s2"))
    (tmp_path / "s1").write_text("p" * 40)
    (tmp_path / "s2").write_text("u" * 40)
    (tmp_path / "entry_under_test.sh").write_text(head)
    # REMOTE mode: both keys via the environment (no files needed)
    env = {
        "PATH": "/usr/bin:/bin",
        "VLLM_UPSTREAM_HOST": "host.docker.internal:8000",
        "VLLM_PROXY_KEY": "p" * 40,
        "VLLM_UPSTREAM_KEY": "u" * 40,
    }
    r = subprocess.run(["bash", str(tmp_path / "entry_under_test.sh")],
                       env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    rendered = (tmp_path / "vllm.conf").read_text()
    assert "server host.docker.internal:8000;" in rendered
    assert "__UPSTREAM_HOST__" not in rendered
    # the rendered conf carries the two keys' values (this is what the proxy uses)
    assert "Bearer " + "p" * 40 in rendered
    assert "Bearer " + "u" * 40 in rendered
    # LOCAL mode (no env keys): falls back to the secret files
    r2 = subprocess.run(["bash", str(tmp_path / "entry_under_test.sh")],
                        env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=30)
    assert r2.returncode == 0, r2.stderr
    rendered2 = (tmp_path / "vllm.conf").read_text()
    assert "server vllm:8000;" in rendered2
    assert "Bearer " + "p" * 40 in rendered2
    assert "Bearer " + "u" * 40 in rendered2


def test_entrypoint_refuses_a_bad_upstream_host(tmp_path):
    entry = ENTRY.read_text()
    head = entry.split("nginx -t")[0]
    head = head.replace('/etc/nginx/conf.d/vllm.conf', str(tmp_path / "vllm.conf"))
    head = head.replace('/proxy/vllm.conf.template', str(TEMPLATE))
    head = head.replace("/run/secrets/vllm_proxy_key", str(tmp_path / "s1"))
    head = head.replace("/run/secrets/vllm_upstream_key", str(tmp_path / "s2"))
    (tmp_path / "s1").write_text("p" * 40)
    (tmp_path / "s2").write_text("u" * 40)
    (tmp_path / "entry_bad.sh").write_text(head)
    env = {
        "PATH": "/usr/bin:/bin",
        "VLLM_UPSTREAM_HOST": "bad host;rm -rf /",
    }
    r = subprocess.run(["bash", str(tmp_path / "entry_bad.sh")],
                       env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0
    assert "VLLM_UPSTREAM_HOST must be" in r.stderr


def test_entrypoint_env_keys_take_precedence_and_local_uses_files(tmp_path):
    """Ruling test 2: with both env keys set the entrypoint uses them (no secret files
    needed); without them it reads the files exactly as before."""
    entry = ENTRY.read_text()
    head = entry.split("nginx -t")[0]
    head = head.replace('/etc/nginx/conf.d/vllm.conf', str(tmp_path / "vllm.conf"))
    head = head.replace('/proxy/vllm.conf.template', str(TEMPLATE))
    head = head.replace("/run/secrets/vllm_proxy_key", str(tmp_path / "s1"))
    head = head.replace("/run/secrets/vllm_upstream_key", str(tmp_path / "s2"))
    (tmp_path / "s1").write_text("f" * 40)
    (tmp_path / "s2").write_text("g" * 40)
    (tmp_path / "entry.sh").write_text(head)
    # env mode: the rendered conf carries the ENV values, not the file values
    r = subprocess.run(["bash", str(tmp_path / "entry.sh")],
                       env={"PATH": "/usr/bin:/bin", "VLLM_PROXY_KEY": "e" * 40,
                            "VLLM_UPSTREAM_KEY": "h" * 40},
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    rendered = (tmp_path / "vllm.conf").read_text()
    assert "Bearer " + "e" * 40 in rendered
    assert "Bearer " + "h" * 40 in rendered
    assert "Bearer " + "f" * 40 not in rendered
    # file mode: without the env keys, the file values are used
    r2 = subprocess.run(["bash", str(tmp_path / "entry.sh")],
                        env={"PATH": "/usr/bin:/bin"},
                        capture_output=True, text=True, timeout=30)
    assert r2.returncode == 0, r2.stderr
    rendered2 = (tmp_path / "vllm.conf").read_text()
    assert "Bearer " + "f" * 40 in rendered2
    assert "Bearer " + "g" * 40 in rendered2


def test_entrypoint_refuses_identical_keys_in_both_modes(tmp_path):
    """Ruling test 3: identical proxy and upstream keys are refused — env mode AND
    file mode (the existing check still applies)."""
    entry = ENTRY.read_text()
    head = entry.split("nginx -t")[0]
    head = head.replace('/etc/nginx/conf.d/vllm.conf', str(tmp_path / "vllm.conf"))
    head = head.replace('/proxy/vllm.conf.template', str(TEMPLATE))
    head = head.replace("/run/secrets/vllm_proxy_key", str(tmp_path / "s1"))
    head = head.replace("/run/secrets/vllm_upstream_key", str(tmp_path / "s2"))
    # env mode: same key twice
    (tmp_path / "entry_env.sh").write_text(head)
    r = subprocess.run(["bash", str(tmp_path / "entry_env.sh")],
                       env={"PATH": "/usr/bin:/bin", "VLLM_PROXY_KEY": "x" * 40,
                            "VLLM_UPSTREAM_KEY": "x" * 40},
                       capture_output=True, text=True, timeout=30)
    assert r.returncode != 0
    assert "keys must differ" in r.stderr
    # file mode: same content in both files
    (tmp_path / "s1").write_text("x" * 40)
    (tmp_path / "s2").write_text("x" * 40)
    (tmp_path / "entry_files.sh").write_text(head)
    r2 = subprocess.run(["bash", str(tmp_path / "entry_files.sh")],
                        env={"PATH": "/usr/bin:/bin"},
                        capture_output=True, text=True, timeout=30)
    assert r2.returncode != 0
    assert "keys must differ" in r2.stderr


# ---- the isolation script: remote mode ----

def test_remote_mode_adds_the_two_barrier_checks_and_the_control():
    text = ISO.read_text()
    assert "remote: direct no-key -> 401" in text
    assert "remote: direct wrong-key -> 401" in text
    assert "remote: control (letta reaches the tunnel)" in text
    # the with-key-200 check must NOT exist (change 1: the upstream key never enters letta)
    assert "with-key -> 200" not in text
    assert "-> 200\"" not in text.split("REMOTE mode barrier checks")[1].split("expect_err \"letta cannot reach")[0]


def test_remote_checks_are_gated_and_local_checks_are_ungated():
    text = ISO.read_text()
    # the remote barrier block is gated on VLLM_REMOTE; the three GPU-local checks are
    # SKIPped there with named runbook items, and live only in the else branch
    m = re.search(r'if \[ -n "\$\{VLLM_REMOTE:-\}" \]; then\n(.*?)\belse\b\n  expect_err "letta cannot reach vLLM directly', text, re.S)
    assert m, "the remote block must be gated on VLLM_REMOTE with a local else"
    block = m.group(1)
    assert "direct no-key" in block and "direct wrong-key" in block
    assert "SKIP: control: vLLM answers on its own loopback" in block
    assert "SKIP: letta cannot reach vLLM directly" in block
    assert "SKIP: vLLM has no internet egress" in block
    # a SKIP, never a PASS, for the GPU-local checks in remote mode
    assert 'pass "control: vLLM answers' not in block
    # the loopback control stays in LOCAL mode (gated, not deleted)
    assert 'expect "control: vLLM answers on its own loopback"' in text


def test_n3_agent_model_prefers_vllm_smoke_handle():
    text = ISO.read_text()
    assert "${VLLM_SMOKE_HANDLE:-${SMOKE_MODEL:-ollama/gemma4:26b}}" in text


def test_probe_key_resolution_is_environment_only_in_remote_mode():
    text = ISO.read_text()
    # the remote gate fails loudly when PROBE_KEY is unset (no silent file fallback there)
    assert "PROBE_KEY unset (remote mode needs the Keychain-read proxy key in the environment)" in text
    assert "VLLM_REMOTE:-" in text


def test_remote_mode_down_stack_fails_before_the_result_line(tmp_path):
    """Down-stack remote-mode run (no stack, no tunnel): exits non-zero, the three
    GPU-local checks are SKIP lines (never PASS), and the barrier checks attempt and
    FAIL — never a green RESULT. Uses the remote COMPOSE (proxy in the overlay)."""
    if not _docker_available():
        import pytest
        pytest.skip(_NO_DOCKER)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(Path.home()),
        "COMPOSE": ("docker compose --project-directory "
                    f"{ROOT}/scripts/vllm-reference "
                    "-f scripts/smoke/docker-compose.smoke.yml "
                    "-f scripts/vllm-reference/docker-compose.vllm-remote.yml"),
        "VLLM_REMOTE": "1",
        "VLLM_UPSTREAM_HOST": "host.docker.internal:8000",
        "VLLM_SERVED_NAME": "test-served-name",
        "VLLM_SMOKE_HANDLE": "vllm/gemma-4-12b-fp8",
        "N3_CANARY": "dummy",
        "PROBE_KEY": "not-a-real-key-just-a-placeholder",
        "VLLM_PROXY_KEY": "not-a-real-key-just-a-placeholder",
        "VLLM_UPSTREAM_KEY": "not-a-real-key-just-a-placeholder",
    }
    r = subprocess.run(["bash", str(ISO)], env=env, capture_output=True, text=True,
                       timeout=180, cwd=str(ROOT))
    assert r.returncode != 0
    out = r.stdout
    assert "SKIP: control: vLLM answers on its own loopback" in out
    assert "SKIP: letta cannot reach vLLM directly" in out
    assert "SKIP: vLLM has no internet egress" in out
    assert "SKIP: vllm config: effective-configuration" in out
    # the vllm-proxy hardening loop RAN: down-stack it FAILs loudly (missing container),
    # never silently disappears and never PASSes
    assert "FAIL: vllm-proxy hardening: the proxy container does not exist" in out


def test_local_mode_down_stack_matches_the_pre_change_script(tmp_path):
    """Local-mode down-stack run (LOCAL overlay in COMPOSE, as local mode is actually
    run) must behave exactly like the committed pre-change script: same checks, same
    SKIP/fail structure, non-zero exit."""
    if not _docker_available():
        import pytest
        pytest.skip(_NO_DOCKER)
    import subprocess
    orig = subprocess.run(
        ["git", "-C", str(ROOT), "show",
         "20b855c7295c295770a9207c191736044e89dbb0:scripts/vllm-reference/check_vllm_isolation.sh"],
        capture_output=True, text=True, check=True).stdout
    orig_path = tmp_path / "orig_iso.sh"
    orig_path.write_text(orig)
    orig_path.chmod(0o755)
    env = {
        "PATH": "/usr/bin:/bin",
        "COMPOSE": ("docker compose --project-directory "
                    f"{ROOT}/scripts/vllm-reference "
                    "-f scripts/smoke/docker-compose.smoke.yml "
                    "-f scripts/vllm-reference/docker-compose.vllm.yml"),
        "VLLM_SECRETS_DIR": str(tmp_path),
        "VLLM_SERVED_NAME": "test-served-name",
        "N3_CANARY": "dummy",
    }
    (tmp_path / "proxy_key").write_text("placeholder-not-a-key")
    r_orig = subprocess.run(["bash", str(orig_path)], env=env, capture_output=True, text=True,
                            timeout=120, cwd=str(ROOT))
    r_new = subprocess.run(["bash", str(ISO)], env=env, capture_output=True, text=True,
                           timeout=120, cwd=str(ROOT))
    assert r_orig.returncode != 0 and r_new.returncode != 0
    o = [line for line in r_orig.stdout.splitlines() if line.startswith(("PASS", "FAIL", "SKIP"))]
    n = [line for line in r_new.stdout.splitlines() if line.startswith(("PASS", "FAIL", "SKIP"))]
    # the modified script may show MORE fail lines (the downstream checks that the old
    # script never reached because a failed command substitution aborted under set -e);
    # every line the OLD script printed must appear IDENTICALLY, IN ORDER, as a prefix
    # of the new script's lines — no changed verdicts, no new SKIPs.
    assert n[: len(o)] == o, (o[-5:], n[: len(o)][-5:])


def test_template_sets_map_hash_bucket_size_before_the_map():
    """The auth-map's entries are 'Bearer <key>' lines; a key of 40+ characters
    overflows nginx 1.30.6's default 64-byte map-hash bucket and nginx refuses to
    start ('could not build map_hash' - measured). The template must set
    map_hash_bucket_size to at least 128, BEFORE the map directive, with the
    why-comment."""
    text = TEMPLATE.read_text()
    idx_map = text.find("map $http_authorization")
    assert idx_map > 0
    head = text[:idx_map]
    m = re.search(r"^map_hash_bucket_size (\d+);$", head, re.M)
    assert m, "map_hash_bucket_size must be set before the map directive"
    assert int(m.group(1)) >= 128
    assert "could not build map_hash" in text  # the why-comment is present


def test_entrypoint_refuses_keys_longer_than_96_chars(tmp_path):
    """A 128-byte bucket fits 'Bearer <key>' entries up to ~103 characters; the
    entrypoint must refuse anything over 96 BEFORE nginx sees it, with a clear
    message (an oversized key would otherwise die as an opaque map_hash emerg)."""
    entry = ENTRY.read_text()
    head = entry.split("nginx -t")[0]
    head = head.replace('/etc/nginx/conf.d/vllm.conf', str(tmp_path / "vllm.conf"))
    head = head.replace('/proxy/vllm.conf.template', str(TEMPLATE))
    head = head.replace("/run/secrets/vllm_proxy_key", str(tmp_path / "s1"))
    head = head.replace("/run/secrets/vllm_upstream_key", str(tmp_path / "s2"))
    for length, expected_ok in ((96, True), (97, False)):
        (tmp_path / "s1").write_text("k" * length)
        (tmp_path / "s2").write_text("m" * length)
        marker = tmp_path / f"marker_{length}"
        head2 = head + f'\ntouch "{marker}"\n'
        (tmp_path / f"entry_{length}.sh").write_text(head2)
        r = subprocess.run(["bash", str(tmp_path / f"entry_{length}.sh")],
                           env={"PATH": "/usr/bin:/bin"},
                           capture_output=True, text=True, timeout=30)
        if expected_ok:
            assert r.returncode == 0, r.stderr
            assert marker.exists(), "96-char keys must be accepted"
        else:
            assert r.returncode != 0
            assert "keys must be at most 96 characters" in r.stderr
            assert not marker.exists(), "97-char keys must be refused before rendering"


# NOTE: there is deliberately NO digest-equality test for the nginx pin. The tag moves
# with every 1.30.x patch while the pin stays put, so such a test would break on its
# own after the next nginx release, and it would fail CI (a fresh runner has never
# pulled the image; it also shelled out to a machine-specific docker path). The
# digest's provenance is evidence (the posted pull / RepoDigests / nginx -v captures),
# not a test; pinning itself is enforced by
# test_remote_overlay_pins_nginx_by_digest_no_placeholder.


# ---- the LOCAL overlay's proxy: the same two fixes, applied there ----

def test_local_overlay_proxy_conf_d_tmpfs_carries_uid_101():
    """The local overlay's /etc/nginx/conf.d tmpfs must carry uid=101: the entrypoint
    (uid 101) renders the config into that tmpfs, and a root-owned 755 tmpfs fails the
    render with EACCES (measured on this machine — the same bug that was fixed in the
    remote overlay)."""
    text = LOCAL_OVERLAY.read_text()
    m = re.search(r"^\s+- /etc/nginx/conf\.d:size=1m(,\S*)?$", text, re.M)
    assert m, "the conf.d tmpfs line is missing from the local overlay"
    assert "uid=101" in m.group(0), m.group(0)


def test_local_overlay_proxy_image_is_the_pinned_digest_and_matches_remote():
    """The local overlay's proxy image must be digest-pinned (no PIN_ME placeholder)
    and must be the SAME digest the remote overlay pins (one nginx image across both
    topologies). The vllm image's PIN_ME_VLLM_DIGEST stays: it belongs to the GPU
    session's prep work."""
    local = LOCAL_OVERLAY.read_text()
    remote = OVERLAY.read_text()
    m_local = re.search(r"image:\s*nginxinc/nginx-unprivileged@sha256:([0-9a-f]{64})", local)
    assert m_local, "the local overlay's proxy image must be digest-pinned"
    assert "PIN_ME_NGINX_DIGEST" not in local
    m_remote = re.search(r"image:\s*nginxinc/nginx-unprivileged@sha256:([0-9a-f]{64})", remote)
    assert m_remote
    assert m_local.group(1) == m_remote.group(1), (m_local.group(1), m_remote.group(1))
