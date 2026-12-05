"""The same-uid gate (N-3): when the server's uid equals the sandbox
uid, tool executions would run with no uid separation from the server —
N-3 broken. The default is REFUSAL with a named error (fail closed, the
U-5 voice); LETTA_SANDBOX_REDUCED_ISOLATION=1 is the operator's explicit
opt-in to the reduced-isolation mode, and the execution then carries the
reduced_isolation marker in the wrapper config so health/status can
report it."""

import asyncio
import importlib
import os
import pwd
import sys
from types import SimpleNamespace

import pytest


def _mod():
    return importlib.import_module("letta.services.tool_sandbox.landlock_sandbox")


@pytest.fixture()
def same_uid_env(monkeypatch):
    """getpwnam("letta") returns the CURRENT uid/gid: the server IS the
    sandbox uid. pwd is imported function-locally in the sandbox module, so
    the patch goes on the pwd module itself."""
    real = pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid())
        return real(name)

    monkeypatch.setattr(pwd, "getpwnam", _fake)
    return _mod()


def _stop_after_gate(monkeypatch, observed):
    """Stub the subprocess exec so the test observes the gate's decision
    (refusal raises; opt-in reaches the exec with the marker applied)
    without running any process."""

    class _FakeProc:
        returncode = 0

        async def communicate(self, input=None):
            return (b"", b"")

    async def _fake_exec(*args, **kwargs):
        observed["args"] = list(args)
        observed["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)


def _run_gate(observed):
    m = _mod()
    lc = m.AsyncToolSandboxLandlock.__new__(m.AsyncToolSandboxLandlock)
    lc.tool_name = "t"

    class _Sbx:
        def fingerprint(self):
            return "test-fingerprint"

    asyncio.run(
        lc._execute_tool_subprocess(
            sbx_config=_Sbx(),
            python_executable=sys.executable,
            wrapper_path="/wrapper.sh",
            wrapper_config={},
            temp_file_path="/tmp/tool.py",
            env={},
            cwd="/tmp",
            timeout=10,
        )
    )
    return observed


def test_same_uid_server_is_refused_by_default(same_uid_env, monkeypatch):
    """RED at 9a8bfb64: the same-uid branch passed silently — the named
    refusal didn't exist. The gate's refusal surfaces as an ERROR result
    carrying the named message (the method converts the refusal into an
    error ToolExecutionResult — fail closed for the caller)."""
    monkeypatch.delenv("LETTA_SANDBOX_REDUCED_ISOLATION", raising=False)
    observed = {}
    _stop_after_gate(monkeypatch, observed)
    m = _mod()
    lc = m.AsyncToolSandboxLandlock.__new__(m.AsyncToolSandboxLandlock)
    lc.tool_name = "t"

    class _Sbx:
        def fingerprint(self):
            return "test-fingerprint"

    result = asyncio.run(
        lc._execute_tool_subprocess(
            sbx_config=_Sbx(),
            python_executable=sys.executable,
            wrapper_path="/wrapper.sh",
            wrapper_config={},
            temp_file_path="/tmp/tool.py",
            env={},
            cwd="/tmp",
            timeout=10,
        )
    )
    assert result.status == "error"
    assert "NO uid separation" in result.stderr[-1]


def test_reduced_isolation_opt_in_runs_with_marker(same_uid_env, monkeypatch):
    """With LETTA_SANDBOX_REDUCED_ISOLATION=1 the execution proceeds, the
    exec runs as the same uid (there is nothing to drop to), the wrapper
    config carries the reduced_isolation marker, and a warning is logged
    once for the reduced-isolation mode."""
    import json

    monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    observed = {}
    _stop_after_gate(monkeypatch, observed)

    # observe the module's own logger directly (robust against the app's
    # logging config): a warning handler appended around the execution
    import logging as _logging

    m = _mod()
    records = []

    class _Rec(_logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Rec(level=_logging.WARNING)
    m.logger.addHandler(handler)
    # the once-per-process flag may already be set by an earlier opted-in
    # execution in the same pytest process (the pipeline tests opt in);
    # reset it so THIS execution's warning is observable
    m._reduced_isolation_warned = False
    try:
        _run_gate(observed)
    finally:
        m.logger.removeHandler(handler)

    # the uid switch is applied only by a root server: on a non-root
    # host the same-uid run passes no switch kwargs at all
    if os.geteuid() == 0:
        assert observed["kwargs"].get("user") == os.getuid()
    else:
        assert "user" not in observed["kwargs"]
        assert "extra_groups" not in observed["kwargs"]
    # the marker reached the wrapper config (argv: "--config", json.dumps(...))
    argv = observed["args"]
    configs = []
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            configs.append(json.loads(argv[i + 1]))
    assert any(c.get("reduced_isolation") == "true" for c in configs)
    # the reduced-isolation warning is logged
    msgs = [r.getMessage().lower() for r in records]
    warned = m._reduced_isolation_warned
    assert any("reduced" in msg and "isolation" in msg for msg in msgs), (
        "no warning observed; records=%r; warned_flag=%r" % (msgs, warned)
    )
