"""Tools are refused on Landlock ABI 1-2 unless the operator opts in.

ABI 1-2 can't restrict file truncation (ABI 3 adds LANDLOCK_ACCESS_FS_TRUNCATE), so a sandboxed tool could
truncate any file the sandbox uid may write. The wrapper now refuses there with a named error unless the
server's LETTA_ALLOW_LANDLOCK_ABI_BELOW_3 is set; the server copies that into the config, as it does for
LETTA_ALLOW_UNSANDBOXED: the tool's own environment never decides). These tests run the real wrapper
main() with only the syscall boundary and process creation replaced.
"""

import importlib
import json
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PLAIN_TOOL = {
    "allow_tcp_connect": False,
    "allow_tcp_bind": False,
    "allowed_read_paths": ["/app"],
    "allowed_write_paths": ["/tmp"],
    "blocked_syscalls": [],
}


class _OsProxy:
    def __init__(self, **overrides):
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(os, name)


def _drive(monkeypatch, capsys, config, abi):
    W = importlib.import_module("letta.bin.letta_landlock_wrapper")
    LC = importlib.import_module("letta.services.tool_sandbox._landlock_ctypes")
    monkeypatch.setattr(LC, "detect_landlock_abi", lambda: abi)
    monkeypatch.setattr(LC, "prctl_set_no_new_privs", lambda: None)
    calls = {"restrict": 0, "exec": 0, "handled_fs": None}

    def fake_ruleset(handled_fs, handled_net, scope):
        calls["handled_fs"] = handled_fs
        return 7

    def fake_add_net(*a, **k):
        if abi < 4:
            raise OSError(22, "EINVAL")

    monkeypatch.setattr(LC, "landlock_create_ruleset", fake_ruleset)
    monkeypatch.setattr(LC, "landlock_add_path_rule", lambda *a, **k: None)
    monkeypatch.setattr(LC, "landlock_add_net_rule", fake_add_net)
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
    argv = ["letta_landlock_wrapper.py", "--config", json.dumps(config), "--", sys.executable, "-P", "/tmp/r2a3_tool.py"]
    monkeypatch.setattr(sys, "argv", argv)
    code = None
    try:
        W.main()
    except SystemExit as e:
        code = e.code
    return code, calls, capsys.readouterr().err


@pytest.mark.parametrize("abi", [1, 2])
def test_refused_below_abi3_without_opt_in(monkeypatch, capsys, abi):
    code, calls, err = _drive(monkeypatch, capsys, dict(PLAIN_TOOL), abi)
    assert code == 1
    assert calls["restrict"] == 0 and calls["exec"] == 0
    assert "LandlockABITooOldError" in err and f"ABI {abi}" in err
    assert "LETTA_ALLOW_LANDLOCK_ABI_BELOW_3" in err


@pytest.mark.parametrize("abi", [1, 2])
def test_runs_below_abi3_with_the_operator_opt_in(monkeypatch, capsys, abi):
    code, calls, err = _drive(monkeypatch, capsys, dict(PLAIN_TOOL, allow_landlock_abi_below_3="true"), abi)
    assert code is None and calls["restrict"] == 1 and calls["exec"] == 1
    assert "truncation is not restricted" in err


@pytest.mark.parametrize("value", ["", "false", "1", "yes"])
def test_only_the_server_written_value_opts_in(monkeypatch, capsys, value):
    # The server writes exactly "true" or ""; anything else in the config is not an opt-in.
    code, calls, _ = _drive(monkeypatch, capsys, dict(PLAIN_TOOL, allow_landlock_abi_below_3=value), 2)
    assert code == 1 and calls["exec"] == 0


def test_the_tool_environment_cannot_opt_in(monkeypatch, capsys):
    monkeypatch.setenv("LETTA_ALLOW_LANDLOCK_ABI_BELOW_3", "true")
    code, calls, _ = _drive(monkeypatch, capsys, dict(PLAIN_TOOL), 2)
    assert code == 1 and calls["exec"] == 0


@pytest.mark.parametrize("abi", [3, 6])
def test_abi3_and_up_unchanged(monkeypatch, capsys, abi):
    code, calls, err = _drive(monkeypatch, capsys, dict(PLAIN_TOOL), abi)
    assert code is None and calls["restrict"] == 1 and calls["exec"] == 1
    assert "LandlockABITooOldError" not in err


def test_server_copies_the_opt_in_from_its_environment():
    src = (ROOT / "letta/services/tool_sandbox/landlock_sandbox.py").read_text()
    assert 'os.environ.get("LETTA_ALLOW_LANDLOCK_ABI_BELOW_3", "")' in src
    assert 'allow_landlock_abi_below_3="true" if _weak_abi else ""' in src


def test_readme_kernel_claim():
    readme = (ROOT / "README.md").read_text()
    assert "bare Linux 5.13+" not in readme
    assert "LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true" in readme
