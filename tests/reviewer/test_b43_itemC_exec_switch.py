"""The subprocess uid switch follows the server's own privilege: a ROOT
server passes user/group/extra_groups (the U-1/U-2 drop); a NON-ROOT
server passes none of them (the switch needs CAP_SETGID/CAP_SETUID —
extra_groups=[] alone fails with PermissionError Errno 1, so every
reduced-isolation execution died at spawn)."""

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


def _run(monkeypatch, euid, sandbox_uid):
    """Run the gate + record the exec kwargs under a patched geteuid."""
    m = _mod()
    import pwd as _pwd

    real = _pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=sandbox_uid, pw_gid=sandbox_uid + 1)
        return real(name)

    monkeypatch.setattr(_pwd, "getpwnam", _fake)
    monkeypatch.setattr(os, "geteuid", lambda: euid)
    observed = {}

    async def _fake_exec(*args, **kwargs):
        observed["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    lc = m.AsyncToolSandboxLandlock.__new__(m.AsyncToolSandboxLandlock)
    lc.tool_name = "t"

    class _Sbx:
        def fingerprint(self):
            return "fp"

    # the decision is made by run() and passed in: root -> the switch;
    # reduced -> none (a different non-root uid is refused upstream)
    mode = "root" if euid == 0 else "reduced"
    _pw = SimpleNamespace(pw_uid=sandbox_uid, pw_gid=sandbox_uid + 1)
    asyncio.run(
        lc._execute_tool_subprocess(
            sbx_config=_Sbx(),
            identity_mode=mode,
            sandbox_pw=_pw,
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


def test_root_server_passes_the_uid_switch(monkeypatch):
    kwargs = _run(monkeypatch, euid=0, sandbox_uid=1000)
    assert kwargs.get("user") == 1000
    assert kwargs.get("group") == 1001
    assert kwargs.get("extra_groups") == []


def test_nonroot_server_passes_no_switch(monkeypatch):
    """THE FIX: a non-root server (any euid != 0) passes no user/group/
    extra_groups — the switch would need CAP_SETGID and fail."""
    kwargs = _run(monkeypatch, euid=1000, sandbox_uid=1000)
    assert "user" not in kwargs
    assert "group" not in kwargs
    assert "extra_groups" not in kwargs


def test_nonroot_server_matching_uid_passes_no_switch(monkeypatch):
    """A non-root server running AS the sandbox uid (the reduced-isolation
    opt-in shape): no switch kwargs — the process already runs as the
    identity the tool gets. (A DIFFERENT non-root uid is refused by the
    gate; see test_b43_itemC_uid_gate.py.)"""
    kwargs = _run(monkeypatch, euid=1000, sandbox_uid=1000)
    assert "user" not in kwargs
    assert "group" not in kwargs
    assert "extra_groups" not in kwargs
