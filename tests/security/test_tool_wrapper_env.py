# The wrapper's os functions are patched
# ersarial security review, fix in .41): network-enabled tools must be
#   refused on ANY kernel that cannot enforce Landlock net rules. The old
#   `abi >= 4` guard let ABI 1-3 kernels run them with unrestricted networking.
# ersarial security review, fix in .41): the wrapper runs BEFORE Landlock
#   and seccomp. Tool-controlled environment (sandbox/agent/runtime env layers)
#   must not reach it:
#   - the wrapper is launched with -I and a fixed environment;
#   - the tool env travels on stdin and is applied only at execve;
#   - the unsandboxed opt-in comes from the server's environment via the config,
#     never from the wrapper's own environment.
# Behaviour tests: they run the REAL wrapper main()/apply_landlock and the REAL
# AsyncToolSandboxLandlock._execute_tool_subprocess, with only the syscall
# boundary and process creation replaced.
import asyncio
import importlib
import io
import json
import os
import sys
from types import SimpleNamespace

import pytest

NET_TOOL = {"allow_tcp_connect": True, "allow_tcp_bind": False,
            "allowed_read_paths": ["/app"], "allowed_write_paths": ["/tmp"], "blocked_syscalls": []}
PLAIN_TOOL = dict(NET_TOOL, allow_tcp_connect=False)


class _OsProxy:
    """The real os module, with a few functions replaced for the wrapper only."""

    def __init__(self, **overrides):
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(os, name)


def _drive(monkeypatch, capsys, config, *, abi, stdin_bytes=None):
    W = importlib.import_module("letta.bin.letta_landlock_wrapper")
    LC = importlib.import_module("letta.services.tool_sandbox._landlock_ctypes")
    monkeypatch.setattr(LC, "detect_landlock_abi", lambda: abi)
    monkeypatch.setattr(LC, "prctl_set_no_new_privs", lambda: None)
    calls = {"restrict": 0, "net_rights": None, "execvp": None, "execvpe": None, "dup2": []}

    def fake_ruleset(handled_fs, handled_net, scope):
        calls["net_rights"] = handled_net
        return 7

    def fake_add_net(*a, **k):
        # a kernel without Landlock net support rejects net rules (the probe sees this)
        if abi < 4:
            raise OSError(22, "EINVAL")

    monkeypatch.setattr(LC, "landlock_create_ruleset", fake_ruleset)
    monkeypatch.setattr(LC, "landlock_add_path_rule", lambda *a, **k: None)
    monkeypatch.setattr(LC, "landlock_add_net_rule", fake_add_net)
    monkeypatch.setattr(LC, "landlock_restrict_self", lambda fd: calls.__setitem__("restrict", calls["restrict"] + 1))
    monkeypatch.setattr(W, "apply_seccomp", lambda cfg: None)
    # rlimits must not be applied to the pytest process itself
    monkeypatch.setattr(W, "apply_rlimits", lambda cfg: None)
    # v2: patch a proxy `os` seen ONLY by the wrapper module. v1 patched the
    # real os.close/os.dup2, which broke pytest's fd capture (progress output
    # was lost from the logs).
    monkeypatch.setattr(W, "os", _OsProxy(
        close=lambda fd: None,
        dup2=lambda a, b: calls["dup2"].append(b),
        execvp=lambda path, args: calls.__setitem__("execvp", (path, list(args))),
        execvpe=lambda path, args, env: calls.__setitem__("execvpe", (path, list(args), dict(env))),
    ))
    if stdin_bytes is not None:
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(stdin_bytes)))
    argv = ["letta_landlock_wrapper.py", "--config", json.dumps(config), "--", sys.executable, "-I", "/tmp/sf_tool.py"]
    monkeypatch.setattr(sys, "argv", argv)
    code = None
    try:
        W.main()
    except SystemExit as e:
        code = e.code
    return code, calls, capsys.readouterr().err


# ---------------------------------------------------------------- 
@pytest.mark.parametrize("abi", [1, 2, 3])
def test_sf4_network_tool_refused_below_abi4(monkeypatch, capsys, abi):
    code, calls, err = _drive(monkeypatch, capsys, NET_TOOL, abi=abi)
    assert code == 1, f"ABI {abi}: a network tool must be refused, got exit {code!r}"
    assert calls["restrict"] == 0 and calls["execvp"] is None and calls["execvpe"] is None
    assert "LandlockNetworkUnsupportedError" in err
    assert f"ABI {abi}" in err, "the refusal must name the kernel's ABI"


@pytest.mark.parametrize("abi", [1, 3])
def test_sf4_bind_only_tool_refused_below_abi4(monkeypatch, capsys, abi):
    code, calls, _ = _drive(monkeypatch, capsys, dict(PLAIN_TOOL, allow_tcp_bind=True), abi=abi)
    assert code == 1 and calls["restrict"] == 0


@pytest.mark.parametrize("abi", [1, 3])
def test_sf4_plain_tool_still_runs_below_abi4(monkeypatch, capsys, abi):
    # v0.16.42: below ABI 3 a tool runs only with the operator's opt-in.
    cfg = dict(PLAIN_TOOL, allow_landlock_abi_below_3="true") if abi < 3 else PLAIN_TOOL
    code, calls, _ = _drive(monkeypatch, capsys, cfg, abi=abi)
    assert code is None and calls["restrict"] == 1
    assert calls["execvp"] is not None


def test_sf4_abi4_net_rejected_message_kept(monkeypatch, capsys):
    W = importlib.import_module("letta.bin.letta_landlock_wrapper")
    monkeypatch.setattr(W, "_probe_net_rules", lambda *a, **k: False)
    code, calls, err = _drive(monkeypatch, capsys, NET_TOOL, abi=4)
    assert code == 1 and "rejects Landlock network rules" in err


# ---------------------------------------------------------------- : wrapper
TOOL_ENV = {"PATH": "/usr/bin:/bin", "MY_SECRET": "s3cr3t", "LD_PRELOAD": "/tmp/evil.so",
            "PYTHONPATH": "/tmp/evil", "LETTA_ALLOW_UNSANDBOXED": "true"}


def test_sf1_wrapper_applies_stdin_env_at_exec(monkeypatch, capsys):
    cfg = dict(PLAIN_TOOL, env_from_stdin=True)
    code, calls, _ = _drive(monkeypatch, capsys, cfg, abi=4, stdin_bytes=json.dumps(TOOL_ENV).encode())
    assert code is None and calls["restrict"] == 1
    assert calls["execvp"] is None, "with env_from_stdin the tool must be exec'd with the stdin env (execvpe)"
    assert calls["execvpe"] is not None and calls["execvpe"][2] == TOOL_ENV
    assert 0 in calls["dup2"], "fd 0 must be pointed at /dev/null before exec"


@pytest.mark.parametrize("payload", [b"", b"not json", b"[1, 2]", b'{"A": 1}', b'{"A=B": "x"}'])
def test_sf1_wrapper_refuses_malformed_stdin_env(monkeypatch, capsys, payload):
    cfg = dict(PLAIN_TOOL, env_from_stdin=True)
    code, calls, err = _drive(monkeypatch, capsys, cfg, abi=4, stdin_bytes=payload)
    assert code == 1, f"malformed tool env {payload!r} must refuse the run"
    assert calls["restrict"] == 0 and calls["execvp"] is None and calls["execvpe"] is None
    assert "LandlockWrapperConfigError" in err


def test_sf1_env_var_alone_does_not_opt_in(monkeypatch, capsys):
    """The wrapper's environment is (was) the tool's: it must not opt out of the sandbox."""
    monkeypatch.setenv("LETTA_ALLOW_UNSANDBOXED", "true")
    code, calls, err = _drive(monkeypatch, capsys, PLAIN_TOOL, abi=0)
    assert code == 1, "LETTA_ALLOW_UNSANDBOXED in the wrapper env must NOT opt in"
    assert calls["execvp"] is None and calls["execvpe"] is None


def test_sf1_config_opt_in_still_works(monkeypatch, capsys):
    monkeypatch.delenv("LETTA_ALLOW_UNSANDBOXED", raising=False)
    code, calls, err = _drive(monkeypatch, capsys, dict(PLAIN_TOOL, allow_unsandboxed="true"), abi=0)
    assert code is None and "explicit operator opt-in" in err
    assert calls["execvp"] is not None


# ---------------------------------------------------------------- : server side
def _launch(monkeypatch, server_opt_in=None):
    import pwd

    mod = importlib.import_module("letta.services.tool_sandbox.landlock_sandbox")
    monkeypatch.setattr(pwd, "getpwnam", lambda n: SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid()))
    # this test exercises the wrapper/env pipeline on a simulated
    # same-uid server; opt in to the same-uid gate's reduced-isolation
    # mode so the gate (which now refuses by default) does not fire
    monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    if server_opt_in is None:
        monkeypatch.delenv("LETTA_ALLOW_UNSANDBOXED", raising=False)
    else:
        monkeypatch.setenv("LETTA_ALLOW_UNSANDBOXED", server_opt_in)
    seen = {}

    class FakeStdin:
        def __init__(self, seen):
            self._seen = seen

        def write(self, data):
            self._seen["stdin_payload"] = data

        async def drain(self):
            return None

        def close(self):
            return None

    class FakeProc:
        returncode = 0

        def __init__(self, seen):
            self.stdin = FakeStdin(seen)

        async def communicate(self, input=None):
            seen["input"] = input
            return b"", b""

        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        seen["args"], seen["kwargs"] = list(args), kwargs
        return FakeProc(seen)

    monkeypatch.setattr(mod.asyncio, "create_subprocess_exec", fake_exec)
    sbx = object.__new__(mod.AsyncToolSandboxLandlock)
    sbx.tool_name = "sf1_probe"
    sbx_config = SimpleNamespace(fingerprint=lambda: "fp")
    asyncio.run(sbx._execute_tool_subprocess(
        identity_mode="reduced",
        sandbox_pw=SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid()),
        sbx_config=sbx_config, python_executable=sys.executable, wrapper_path="/app/letta/bin/letta_landlock_wrapper.py",
        wrapper_config=dict(PLAIN_TOOL), temp_file_path="/tmp/exec-x/tool.py", env=dict(TOOL_ENV),
        cwd="/tmp/exec-x", timeout=5,
    ))
    return seen


def test_sf1_wrapper_launched_isolated(monkeypatch):
    seen = _launch(monkeypatch)
    args, kwargs = seen["args"], seen["kwargs"]
    assert args[0] == sys.executable and args[1] == "-I" and args[2].endswith("letta_landlock_wrapper.py"), (
        f"the wrapper interpreter must run with -I: {args[:3]}"
    )
    env = kwargs["env"]
    for k in ("LD_PRELOAD", "PYTHONPATH", "MY_SECRET", "LETTA_ALLOW_UNSANDBOXED"):
        assert k not in env, f"tool env var {k} reached the wrapper's own environment"
    assert env.get("LETTA_SANDBOXED_TOOL_EXECUTION") == "1" and env.get("HOME") == "/tmp/exec-x"
    assert kwargs.get("stdin") == asyncio.subprocess.PIPE
    # the env is written to stdin directly (bounded-output read on the
    # output side), so the mocked process's stdin received it unchanged
    assert json.loads(seen["stdin_payload"].decode()) == TOOL_ENV, "the tool env must be sent unchanged on stdin"
    cfg = json.loads(args[args.index("--config") + 1])
    assert cfg["env_from_stdin"] is True
    assert str(cfg.get("allow_unsandboxed") or "").lower() != "true"
    # the tool's own argv: -- <python> -I <script> (v0.16.44 security fix)
    dd = args.index("--")
    # the tool interpreter now runs -u -W ignore alongside -I (the
    # PYTHONUNBUFFERED/PYTHONWARNINGS env vars left with the env rule)
    assert args[dd + 1:] == [sys.executable, "-I", "-u", "-W", "ignore", "/tmp/exec-x/tool.py"]


def test_sf1_server_opt_in_reaches_config(monkeypatch):
    seen = _launch(monkeypatch, server_opt_in="true")
    cfg = json.loads(seen["args"][seen["args"].index("--config") + 1])
    assert cfg["allow_unsandboxed"] == "true"
