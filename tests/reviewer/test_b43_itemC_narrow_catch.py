"""The narrowed FileNotFoundError: in reduced mode a probe file removed
before the read must raise (the tolerant handler is scoped to the setpriv
spawn in the root branch only)."""

import asyncio
import importlib
from types import SimpleNamespace

import pytest


def _mod():
    return importlib.import_module("letta.services.tool_sandbox.landlock_sandbox")


def test_reduced_probe_missing_file_raises(monkeypatch, tmp_path):
    """In reduced mode, the probe file vanishing between creation and the
    read must FAIL, not pass silently (the tolerant FileNotFoundError
    handler wraps only the setpriv spawn in the root branch)."""
    m = _mod()
    import pwd as _pwd

    real = _pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=1000, pw_gid=1001)
        return real(name)

    monkeypatch.setattr(_pwd, "getpwnam", _fake)
    probe = tmp_path / ".uid_probe"
    seen = {}

    async def _fake_exec(*args, **kwargs):
        seen["ran"] = True

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    lc = m.AsyncToolSandboxLandlock.__new__(m.AsyncToolSandboxLandlock)
    lc.tool_name = "t"

    class _Sbx:
        def fingerprint(self):
            return "fp"

    real_open = open

    def _vanishing_open(file, mode="r", *a, **k):
        if str(file).endswith(".uid_probe") and "r" in mode:
            # simulate the file being removed before the read
            probe.unlink(missing_ok=True)
        return real_open(file, mode, *a, **k)

    import builtins

    monkeypatch.setattr(builtins, "open", _vanishing_open)

    with pytest.raises(FileNotFoundError):
        asyncio.run(
            lc._traversal_probe(str(tmp_path), "reduced")
        )
    assert "ran" not in seen


def test_exec_stage_unknown_mode_fails_closed(monkeypatch):
    """An identity_mode outside {root, reduced} is refused by name at the
    exec stage: a future caller passing a wrong value must not silently
    run tools with no switch and no marker."""
    m = _mod()
    lc = m.AsyncToolSandboxLandlock.__new__(m.AsyncToolSandboxLandlock)
    lc.tool_name = "t"

    with pytest.raises(RuntimeError) as exc:
        asyncio.run(
            lc._execute_tool_subprocess(
                sbx_config=SimpleNamespace(fingerprint=lambda: "fp"),
                identity_mode="same_uid",
                sandbox_pw=SimpleNamespace(pw_uid=1000, pw_gid=1001),
                python_executable="/bin/true",
                wrapper_path="/wrapper.sh",
                wrapper_config={},
                temp_file_path="/tmp/tool.py",
                env={},
                cwd="/tmp",
                timeout=10,
            )
        )
    assert "Unknown sandbox identity mode" in str(exc.value)
    assert "same_uid" in str(exc.value)
