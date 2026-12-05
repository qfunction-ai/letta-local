"""The uid gate covers every non-root server: running AS the sandbox uid
is the reduced-isolation mode (refuse unless opted in); running as any
OTHER non-root uid is refused ALWAYS — the opt-in does not cover it."""

import asyncio
import importlib
import os
import sys
from types import SimpleNamespace


def _mod():
    return importlib.import_module("letta.services.tool_sandbox.landlock_sandbox")


class _FakeProc:
    returncode = 0

    async def communicate(self, input=None):
        return (b"", b"")


def _run(monkeypatch, euid, sandbox_uid, opt_in):
    """Drive the real gate under a patched identity; returns the exec
    kwargs when it proceeds, or raises the gate's RuntimeError."""
    m = _mod()
    import pwd as _pwd

    real = _pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=sandbox_uid, pw_gid=sandbox_uid + 1)
        return real(name)

    monkeypatch.setattr(_pwd, "getpwnam", _fake)
    monkeypatch.setattr(os, "geteuid", lambda: euid)
    if opt_in:
        monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    else:
        monkeypatch.delenv("LETTA_SANDBOX_REDUCED_ISOLATION", raising=False)
    observed = {}

    async def _fake_exec(*args, **kwargs):
        observed["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    lc = m.AsyncToolSandboxLandlock.__new__(m.AsyncToolSandboxLandlock)
    lc.tool_name = "t"

    class _Sbx:
        def fingerprint(self):
            return "fp"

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
    return observed["kwargs"]


def _run_result(monkeypatch, euid, sandbox_uid, opt_in):
    """Like _run but returns the ToolExecutionResult (refusals convert to
    error results)."""
    m = _mod()
    import pwd as _pwd

    real = _pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=sandbox_uid, pw_gid=sandbox_uid + 1)
        return real(name)

    monkeypatch.setattr(_pwd, "getpwnam", _fake)
    monkeypatch.setattr(os, "geteuid", lambda: euid)
    if opt_in:
        monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    else:
        monkeypatch.delenv("LETTA_SANDBOX_REDUCED_ISOLATION", raising=False)

    async def _fake_exec(*args, **kwargs):
        raise AssertionError("the exec must not run for a refused gate")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    lc = m.AsyncToolSandboxLandlock.__new__(m.AsyncToolSandboxLandlock)
    lc.tool_name = "t"

    class _Sbx:
        def fingerprint(self):
            return "fp"

    return asyncio.run(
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


def test_nonroot_different_uid_refused_without_opt_in(monkeypatch):
    """(c) euid=1001, sandbox=1000, no opt-in: refused with the named
    error naming both uids. The refusal surfaces as an error result (the
    method converts it)."""
    result = _run_result(monkeypatch, euid=1001, sandbox_uid=1000, opt_in=False)
    assert result.status == "error"
    msg = str(result.stderr[-1])
    assert "neither root nor the sandbox uid" in msg
    assert "1001" in msg and "1000" in msg


def test_nonroot_different_uid_refused_WITH_opt_in(monkeypatch):
    """(c) the same shape WITH the opt-in set: still refused — the opt-in
    covers only running AS the sandbox uid."""
    result = _run_result(monkeypatch, euid=1001, sandbox_uid=1000, opt_in=True)
    assert result.status == "error"
    assert "neither root nor the sandbox uid" in str(result.stderr[-1])


def test_nonroot_same_uid_refused_without_opt_in(monkeypatch):
    """(b) euid=sandbox uid without the opt-in: refused."""
    result = _run_result(monkeypatch, euid=1000, sandbox_uid=1000, opt_in=False)
    assert result.status == "error"
    assert "running as the sandbox uid" in str(result.stderr[-1])


def test_openshift_arbitrary_uid_refused(monkeypatch):
    """(c) the enterprise shape: an OpenShift restricted-v2 arbitrary uid
    (1000650000) with the sandbox at 1000 — refused, opt-in or not."""
    result = _run_result(monkeypatch, euid=1000650000, sandbox_uid=1000, opt_in=False)
    assert result.status == "error"
    result = _run_result(monkeypatch, euid=1000650000, sandbox_uid=1000, opt_in=True)
    assert result.status == "error"
    assert "neither root nor the sandbox uid" in str(result.stderr[-1])


def test_health_helper_false_for_different_uid(monkeypatch):
    """The health helper follows the gate: a different-uid non-root server
    is NOT reduced isolation even with the opt-in set."""
    m = _mod()
    import pwd as _pwd

    real = _pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=1000, pw_gid=1001)
        return real(name)

    monkeypatch.setattr(_pwd, "getpwnam", _fake)
    monkeypatch.setattr(os, "geteuid", lambda: 1001)
    monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    assert m.reduced_isolation_opt_in_active() is False
