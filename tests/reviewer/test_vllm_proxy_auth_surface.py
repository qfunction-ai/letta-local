"""The vLLM proxy's auth surface: the entrypoint's key charset and the
conf template's map key form. The key charset is [A-Za-z0-9] so the
template can embed it in a regex map key unescaped, and that map key is
anchored and case-sensitive."""

import pathlib

ENTRYPOINT = "scripts/vllm-reference/proxy/entrypoint.sh"
TEMPLATE = "scripts/vllm-reference/proxy/vllm.conf.template"


def _entry():
    return pathlib.Path(ENTRYPOINT).read_text()


def _template():
    return pathlib.Path(TEMPLATE).read_text()


def test_the_key_charset_is_alphanumeric_only():
    source = _entry()
    assert "*[!A-Za-z0-9]*) " in source, "the charset case must reject everything but [A-Za-z0-9]"
    assert "*[!A-Za-z0-9_-]*" not in source, "the dash/underscore allowance must be gone"
    assert "[A-Za-z0-9] only" in source, "the fatal message names the tightened charset"
    assert "(since v0.16.44 '-' and '_' are refused)" in source, "the message names the upgrade change for ENT-1"


def test_the_map_key_is_anchored_and_case_sensitive():
    source = _template()
    assert '"~^Bearer __PROXY_KEY__$"' in source, "the map key must be the anchored case-sensitive form"
    assert "matched without anchoring" not in source, "the comment must not claim plain strings were unanchored"
    assert "without regard to case" in source, "the comment must state the case-insensitivity of plain strings"
    assert '"Bearer __PROXY_KEY__"' not in source, "the plain string map key must be gone"


def test_the_template_still_carries_the_upstream_and_bucket_settings():
    source = _template()
    assert "map_hash_bucket_size 128;" in source
    assert "server __UPSTREAM_HOST__;" in source


def test_a_key_with_an_underscore_is_refused_with_the_upgrade_message():
    """ENT-1: a deployment whose existing key contains '_' must fail with
    the message that says what changed, not a bare charset error."""
    import subprocess

    entry = pathlib.Path(ENTRYPOINT).read_text()
    head = entry.split("nginx -t")[0]
    head = head.replace('/etc/nginx/conf.d/vllm.conf', "/dev/null")
    head = head.replace("/run/secrets/vllm_proxy_key", "/dev/null")
    head = head.replace("/run/secrets/vllm_upstream_key", "/dev/null")
    script = pathlib.Path("/tmp") / "entry_charset_under_test.sh"
    script.write_text(head)
    env = {
        "PATH": "/usr/bin:/bin",
        "VLLM_PROXY_KEY": "a" * 31 + "_",
        "VLLM_UPSTREAM_KEY": "b" * 32,
    }
    r = subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 1
    assert "keys must be [A-Za-z0-9] only" in r.stderr
    assert "since v0.16.44" in r.stderr and "'_' are refused" in r.stderr
