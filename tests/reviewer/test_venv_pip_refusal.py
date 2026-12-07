# tests/reviewer/test_rr1_venv_pip.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# RR-1 (.41 security re-review of the fix batch):
#  F1  In venv mode the Landlock wrapper was started with the TOOL VENV's python.
#      Its site-packages is filled from tool pip_requirements, and .pth files /
#      packages there run even under -I, i.e. before Landlock and seccomp. The
#      wrapper must always start on the server's own interpreter; the venv python
#      is only the tool interpreter after "--".
#  F2  LETTA_ALLOW_UNSANDBOXED accepts the same values as the LOCAL executor and
#      /health ("1", "true", "yes"), normalised on the server side.
#  P2  pip requirement names/versions were not validated and went straight into
#      pip's argv: a name like "--no-binary=:all:" was parsed as an OPTION (sdist
#      builds back on). Invalid requirements are refused before pip runs, and the
#      package list follows a "--" separator.
# Behaviour tests against the real code; process creation and subprocess are stubbed.
import asyncio
import importlib
import json
import os
import sys
from types import SimpleNamespace

import pytest

VENV_PY = "/tmp/rr1-sbx/venv/bin/python3"
SCRIPT = "/tmp/rr1-exec/tool.py"


def _launch(monkeypatch, *, python_executable, server_opt_in=None):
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

    class FakeProc:
        returncode = 0

        async def communicate(self, input=None):
            return b"", b""

        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        seen["args"] = list(args)
        return FakeProc()

    monkeypatch.setattr(mod.asyncio, "create_subprocess_exec", fake_exec)
    sbx = object.__new__(mod.AsyncToolSandboxLandlock)
    sbx.tool_name = "rr1_probe"
    asyncio.run(sbx._execute_tool_subprocess(
        sbx_config=SimpleNamespace(fingerprint=lambda: "fp"),
        identity_mode="reduced",
        sandbox_pw=SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid()),
        python_executable=python_executable,
        wrapper_path="/app/letta/bin/letta_landlock_wrapper.py",
        wrapper_config={"allowed_read_paths": [], "allowed_write_paths": [], "allow_tcp_connect": False},
        temp_file_path=SCRIPT, env={"PATH": "/usr/bin:/bin"}, cwd="/tmp/rr1-exec", timeout=5,
    ))
    return seen["args"]


# ---------------------------------------------------------------- F1
def test_rr1_wrapper_starts_on_server_interpreter_in_venv_mode(monkeypatch):
    args = _launch(monkeypatch, python_executable=VENV_PY)
    assert args[0] == sys.executable, (
        f"the pre-sandbox wrapper must run on the server's interpreter, not the tool venv's: {args[0]!r}"
    )
    assert args[1] == "-I" and args[2].endswith("letta_landlock_wrapper.py")
    dd = args.index("--")
    assert args[dd + 1:] == [VENV_PY, "-P", SCRIPT], "the venv python is the TOOL interpreter, after the sandbox"


def test_rr1_non_venv_mode_unchanged(monkeypatch):
    args = _launch(monkeypatch, python_executable=sys.executable)
    assert args[0] == sys.executable and args[args.index("--") + 1:] == [sys.executable, "-P", SCRIPT]


# ---------------------------------------------------------------- F2
@pytest.mark.parametrize("value,expected", [
    ("true", "true"), ("TRUE", "true"), ("1", "true"), ("yes", "true"), (" true ", "true"),
    ("false", ""), ("0", ""), ("", ""), ("no", ""),
])
def test_rr1_opt_in_values_normalised(monkeypatch, value, expected):
    args = _launch(monkeypatch, python_executable=sys.executable, server_opt_in=value)
    cfg = json.loads(args[args.index("--config") + 1])
    assert cfg["allow_unsandboxed"] == expected, f"LETTA_ALLOW_UNSANDBOXED={value!r} -> {cfg['allow_unsandboxed']!r}"


# ---------------------------------------------------------------- P2
def _install(monkeypatch, *, sandbox_reqs=(), tool_reqs=(), user=False):
    helper = importlib.import_module("letta.services.helpers.tool_execution_helper")
    PipRequirement = importlib.import_module("letta.schemas.pip_requirement").PipRequirement
    LocalSandboxConfig = importlib.import_module("letta.schemas.sandbox_config").LocalSandboxConfig
    calls = []
    monkeypatch.setattr(helper, "run_subprocess", lambda cmd, env=None, fail_msg="": calls.append(list(cmd)))
    cfg = LocalSandboxConfig(sandbox_dir="/tmp/rr1-sbx", use_venv=False,
                             pip_requirements=[PipRequirement(name=n, version=v) for n, v in sandbox_reqs])
    tool = SimpleNamespace(name="rr1_tool", pip_requirements=[PipRequirement(name=n, version=v) for n, v in tool_reqs])
    err = None
    try:
        helper.install_pip_requirements_for_sandbox(cfg, upgrade=True, user_install_if_no_venv=user, env={}, tool=tool)
    except Exception as e:  # noqa: BLE001 — asserted below
        err = e
    return calls, err


@pytest.mark.parametrize("name", ["--no-binary=:all:", "--index-url=https://evil.example/simple", "-e", "x y",
                                  "pkg;os", "git+https://evil.example/x.git", "../x", "pkg @ https://evil.example/x.whl"])
@pytest.mark.parametrize("where", ["sandbox", "tool"])
def test_rr1_invalid_requirement_name_refused_before_pip(monkeypatch, name, where):
    kw = {"sandbox_reqs": [(name, None)]} if where == "sandbox" else {"tool_reqs": [(name, None)]}
    calls, err = _install(monkeypatch, **kw)
    assert calls == [], f"pip must not run with requirement name {name!r}: {calls}"
    assert isinstance(err, ValueError) and "invalid package name" in str(err)


@pytest.mark.parametrize("version", ["--pre", "1.0 --no-binary=:all:", ">=1"])
def test_rr1_invalid_version_refused_before_pip(monkeypatch, version):
    calls, err = _install(monkeypatch, tool_reqs=[("requests", version)])
    assert calls == [] and isinstance(err, ValueError) and "invalid version" in str(err)


def test_rr1_valid_requirements_follow_the_separator(monkeypatch):
    calls, err = _install(monkeypatch, sandbox_reqs=[("requests", "2.31.0")],
                          tool_reqs=[("uvicorn[standard]", None), ("pydantic>=2,<3", None)], user=True)
    assert err is None and len(calls) == 1
    cmd = calls[0]
    dd = cmd.index("--")
    assert cmd[dd + 1:] == ["requests==2.31.0", "uvicorn[standard]", "pydantic>=2,<3"]
    opts = cmd[:dd]
    assert "--only-binary=:all:" in opts and "--upgrade" in opts and "--user" in opts, opts
