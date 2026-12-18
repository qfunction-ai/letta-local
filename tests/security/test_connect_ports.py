"""Network-enabled sandboxed tools can resolve hostnames.

The sandbox resolves over TCP (RES_OPTIONS=use-vc; seccomp denies UDP), but the Landlock connect rules
allowed only 80 and 443, so every hostname lookup from a network-enabled tool failed (probe v2, 7293884059).
The connect ports are now a validated setting: default 53, 443 (plain-HTTP 80 left the v0.16.44 default); replaceable with
LETTA_LANDLOCK_TCP_CONNECT_PORTS (a sandbox config's allowed_tcp_connect_ports may narrow it); the internal PostgreSQL,
Redis and server API ports refused (a Landlock port rule opens a port on every address, loopback included).
The server passes the list to the wrapper, and the wrapper checks it again.
"""

import importlib
import json
import os
import pathlib
import sys

import pytest
from pydantic import ValidationError

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV = "LETTA_LANDLOCK_TCP_CONNECT_PORTS"
CONNECT = 1 << 1  # LANDLOCK_ACCESS_NET_CONNECT_TCP


def _config(**kwargs):
    from letta.schemas.sandbox_config import LandlockSandboxConfig

    return LandlockSandboxConfig(**kwargs)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def test_default_includes_dns():
    assert _config().allowed_tcp_connect_ports == [53, 443]


def test_env_var_replaces_the_default(monkeypatch):
    monkeypatch.setenv(ENV, "443, 3128")
    assert _config().allowed_tcp_connect_ports == [443, 3128]


def test_explicit_config_narrows_the_env_list(monkeypatch):
    # (security ): a config may narrow the operator's list, not add to it (test_connect_ports_scope.py)
    monkeypatch.setenv(ENV, "443, 3128")
    assert _config(allowed_tcp_connect_ports=[443]).allowed_tcp_connect_ports == [443]


def test_duplicates_removed_and_sorted():
    assert _config(allowed_tcp_connect_ports=[443, 53, 443]).allowed_tcp_connect_ports == [53, 443]


@pytest.mark.parametrize("value", ["abc", "53,x", ",", "80;443"])
def test_env_var_garbage_refused(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    with pytest.raises(ValidationError):
        _config()


@pytest.mark.parametrize("ports", [[], [0], [65536], [-1], [True]])
def test_bad_ports_refused(ports):
    with pytest.raises(ValidationError):
        _config(allowed_tcp_connect_ports=ports)


@pytest.mark.parametrize("port", [5432, 6379, 8283])
def test_reserved_ports_refused(port):
    with pytest.raises(ValidationError, match=str(port)):
        _config(allowed_tcp_connect_ports=[443, port])


@pytest.mark.parametrize("port", [5432, 6379, 8283])
def test_reserved_ports_refused_from_env(monkeypatch, port):
    monkeypatch.setenv(ENV, f"443,{port}")
    with pytest.raises(ValidationError, match=str(port)):
        _config()


def test_server_passes_the_ports_to_the_wrapper():
    src = (ROOT / "letta/services/tool_sandbox/landlock_sandbox.py").read_text()
    assert '"allowed_tcp_connect_ports": landlock_config.allowed_tcp_connect_ports,' in src


class _OsProxy:
    def __init__(self, **overrides):
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(os, name)


def _drive_wrapper(monkeypatch, capsys, config):
    W = importlib.import_module("letta.bin.letta_landlock_wrapper")
    LC = importlib.import_module("letta.services.tool_sandbox._landlock_ctypes")
    monkeypatch.setattr(LC, "detect_landlock_abi", lambda: 4)
    monkeypatch.setattr(LC, "prctl_set_no_new_privs", lambda: None)
    monkeypatch.setattr(W, "_probe_net_rules", lambda *a, **k: True)
    calls = {"net_rules": [], "restrict": 0, "exec": 0}
    monkeypatch.setattr(LC, "landlock_create_ruleset", lambda *a: 7)
    monkeypatch.setattr(LC, "landlock_add_path_rule", lambda *a, **k: None)
    monkeypatch.setattr(LC, "landlock_add_net_rule", lambda fd, right, port=0: calls["net_rules"].append((right, port)))
    monkeypatch.setattr(LC, "landlock_restrict_self", lambda fd: calls.__setitem__("restrict", calls["restrict"] + 1))
    monkeypatch.setattr(W, "apply_seccomp", lambda cfg: None)
    monkeypatch.setattr(W, "apply_rlimits", lambda cfg: None)
    monkeypatch.setattr(
        W,
        "os",
        _OsProxy(
            close=lambda fd: None,
            dup2=lambda a, b: None,
            execvp=lambda path, args: calls.__setitem__("exec", calls["exec"] + 1),
            execvpe=lambda path, args, env: calls.__setitem__("exec", calls["exec"] + 1),
        ),
    )
    argv = ["letta_landlock_wrapper.py", "--config", json.dumps(config), "--", sys.executable, "-P", "/tmp/p30_tool.py"]
    monkeypatch.setattr(sys, "argv", argv)
    code = None
    try:
        W.main()
    except SystemExit as e:
        code = e.code
    return code, calls, capsys.readouterr().err


NET_TOOL = {
    "allow_tcp_connect": True,
    "allow_tcp_bind": False,
    "allowed_read_paths": ["/app"],
    "allowed_write_paths": ["/tmp"],
    "blocked_syscalls": [],
}


def test_wrapper_default_includes_dns(monkeypatch, capsys):
    code, calls, _ = _drive_wrapper(monkeypatch, capsys, dict(NET_TOOL))
    assert code in (None, 0)
    assert sorted(p for r, p in calls["net_rules"] if r == CONNECT) == [53, 443]


def test_wrapper_refuses_a_reserved_port(monkeypatch, capsys):
    code, calls, err = _drive_wrapper(monkeypatch, capsys, dict(NET_TOOL, allowed_tcp_connect_ports=[443, 5432]))
    assert code == 1
    assert "5432" in err
    assert calls["restrict"] == 0 and calls["exec"] == 0
    assert (CONNECT, 5432) not in calls["net_rules"]


def test_rig_probes_hostname_resolution():
    rig = (ROOT / "scripts/smoke/smoke_test.sh").read_text()
    assert 'socket.getaddrinfo("letta", 8283, type=socket.SOCK_STREAM)' in rig
    assert 'results["27.5-dns"] = "RESOLVED"' in rig and 'out["dns"] = "RESOLVED"' in rig
    assert 'verdict_check27_dns "${R27_REPORT}" "${PC_RAW}"' in rig
    assert "\nEXPECTED=87\n" in rig  # 82 + 27.0-neg and the grant (the no-grant refusal with its audit trace)
    # the grants design: the negative run precedes the grant, and the grant
    # rides the admin network-grant route; the refusal's audit event is the
    # negative's trace (the wording travels through the LLM relay, so the
    # rig asserts the event, not the sentence)
    assert "tool_denied" in rig and "network-grant" in rig
    assert "letta/schemas/sandbox_config.py \\\n         letta/services/mcp/http_guard.py; do" in rig
    # the verdict function is covered by the rig self-test (both directions)
    assert '_probe "check 27 dns verdict fn' in rig and '_probe_clean "check 27 dns verdict fn' in rig
