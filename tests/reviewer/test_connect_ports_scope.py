"""v0.16.42 connect ports: the operator's list governs (reviewer-authored; independent review F3).

- adversarial M-4: the auto-created default sandbox config stored the default ports, so a later
  LETTA_LANDLOCK_TCP_CONNECT_PORTS never applied while the startup report said it did. A stored config now
  keeps the ports only when they differ from the operator's list, and a stored config without ports follows the
  current setting. With an invalid setting every Landlock tool run fails, and the report now says so.
- security L-1: the reserved ports missed the server's PORT when it isn't 8283 and the in-container
  OpenTelemetry collector (4317, 4318, 8888). Sandbox configs can be created by any org user, so a config may now
  only narrow the operator's list (LETTA_LANDLOCK_TCP_CONNECT_PORTS, or the default 53, 80, 443), not add to it.
"""

import ast
import pathlib

import pytest
from pydantic import ValidationError

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV = "LETTA_LANDLOCK_TCP_CONNECT_PORTS"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv("PORT", raising=False)


def _landlock(**kwargs):
    from letta.schemas.sandbox_config import LandlockSandboxConfig

    return LandlockSandboxConfig(**kwargs)


def _stored(config):
    from letta.schemas.sandbox_config import sandbox_config_to_store

    return sandbox_config_to_store(config)


def _reread(stored):
    from letta.schemas.sandbox_config import SandboxConfig, SandboxType

    return SandboxConfig(type=SandboxType.LANDLOCK, config=stored).get_landlock_config()


# --- M-4: stored configs follow the operator's setting ---


def test_the_default_config_is_stored_without_ports():
    assert "allowed_tcp_connect_ports" not in _stored(_landlock())


def test_a_stored_default_follows_a_later_setting(monkeypatch):
    stored = _stored(_landlock())
    monkeypatch.setenv(ENV, "443")
    assert _reread(stored).allowed_tcp_connect_ports == [443]


def test_a_default_made_under_a_setting_follows_a_later_one(monkeypatch):
    monkeypatch.setenv(ENV, "443")
    stored = _stored(_landlock())
    assert "allowed_tcp_connect_ports" not in stored
    monkeypatch.setenv(ENV, "443, 3128")
    assert _reread(stored).allowed_tcp_connect_ports == [443, 3128]


def test_a_narrower_config_keeps_its_ports(monkeypatch):
    stored = _stored(_landlock(allowed_tcp_connect_ports=[443]))
    assert stored["allowed_tcp_connect_ports"] == [443]
    monkeypatch.setenv(ENV, "443, 3128")
    assert _reread(stored).allowed_tcp_connect_ports == [443]


def test_both_manager_paths_store_through_the_helper():
    """create_or_update (new and existing rows) and update_sandbox_config_async persist via sandbox_config_to_store."""
    tree = ast.parse((ROOT / "letta/services/sandbox_config_manager.py").read_text())
    calls = {}
    for fn in ast.walk(tree):
        if isinstance(fn, ast.AsyncFunctionDef):
            calls[fn.name] = sum(
                1 for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "sandbox_config_to_store"
            )
    assert calls.get("create_or_update_sandbox_config_async", 0) >= 1
    assert calls.get("update_sandbox_config_async", 0) >= 1


# --- L-1: configs only narrow; more reserved ports ---


def test_a_config_may_not_add_a_port_to_the_default():
    with pytest.raises(ValidationError, match="8443"):
        _landlock(allowed_tcp_connect_ports=[443, 8443])


def test_a_config_may_not_add_a_port_to_the_operator_list(monkeypatch):
    monkeypatch.setenv(ENV, "443")
    with pytest.raises(ValidationError, match="80"):
        _landlock(allowed_tcp_connect_ports=[80])
    assert _landlock(allowed_tcp_connect_ports=[443]).allowed_tcp_connect_ports == [443]


def test_the_operator_can_add_a_port(monkeypatch):
    monkeypatch.setenv(ENV, "443, 3128")
    assert _landlock(allowed_tcp_connect_ports=[3128]).allowed_tcp_connect_ports == [3128]


@pytest.mark.parametrize("port", [4317, 4318, 8888])
def test_collector_ports_are_reserved(port, monkeypatch):
    from letta.services.tool_sandbox.net_ports import validate_connect_ports

    with pytest.raises(ValueError, match=str(port)):
        validate_connect_ports([443, port])
    monkeypatch.setenv(ENV, f"443,{port}")
    with pytest.raises(ValidationError, match=str(port)):
        _landlock()


def test_the_server_port_is_reserved_when_not_8283(monkeypatch):
    from letta.services.tool_sandbox.net_ports import validate_connect_ports

    monkeypatch.setenv("PORT", "9000")
    with pytest.raises(ValueError, match="9000"):
        validate_connect_ports([9000])
    monkeypatch.setenv(ENV, "443,9000")
    with pytest.raises(ValidationError, match="9000"):
        _landlock()
    monkeypatch.setenv("PORT", "not-a-port")
    assert validate_connect_ports([9000]) == [9000]


# --- the startup report ---


def test_the_report_says_configs_can_narrow():
    from letta.services.tool_sandbox.sandbox_report import decide

    assert decide("landlock", 8, True, {})[1].endswith("(the default; a sandbox config can narrow it)")


@pytest.mark.parametrize("value", ["443,5432", "abc", "443,4317"])
def test_an_invalid_setting_refuses_every_tool_in_the_report(value):
    from letta.services.tool_sandbox.sandbox_report import decide

    tools, network = decide("landlock", 8, True, {ENV: value})
    assert tools.startswith("refused: ") and ENV in tools, tools
    assert network.startswith("refused: "), network


def test_an_invalid_setting_on_a_refusing_kernel_keeps_the_kernel_reason():
    from letta.services.tool_sandbox.sandbox_report import decide

    tools, network = decide("landlock", 6, False, {ENV: "abc"})
    assert tools.startswith("refused: ") and ENV in tools
    assert network == "refused: Landlock ABI 6, but this kernel rejects Landlock network rules"
