# tests/reviewer/test_rr4_venv_refused.py  (reviewer-authored, Protocol v1.1; commit unchanged)
# RR-4 (the maintainer, 2026-11-29 22:21 PT: "We'll refuse use_venv in .41"):
#   a tool venv installs pip packages as the server user, and its python then runs
#   that code outside the sandbox on every call. v0.16.41 refuses use_venv at every
#   entry point: tool runs in the Landlock and LOCAL sandboxes (before any env, venv
#   or file work), the recreate-venv route (400), and the startup autoreload.
# Also RR-3 follow-up: "evil-1.0.tar.gz[x]" is still a local archive to pip (it strips
#   the extras first), so it is refused too.
import asyncio
import importlib
from types import SimpleNamespace

import pytest


class _Reached(Exception):
    pass


def _cfg(use_venv):
    return SimpleNamespace(use_venv=use_venv, sandbox_dir="/tmp/rr4-sbx", venv_name="venv",
                           pip_requirements=[])


def _run_sandbox(monkeypatch, cls_path, getter, use_venv):
    mod_name, cls_name = cls_path.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    sbx = object.__new__(cls)
    cfg = _cfg(use_venv)
    sbx.provided_sandbox_config = SimpleNamespace(**{getter: (lambda: cfg)}, id="sbx-rr4")
    sbx.tool_name = "rr4_probe"

    async def _gather(*a, **k):
        raise _Reached()

    async def _prepare(*a, **k):
        raise AssertionError("a tool venv was prepared (RR-4)")

    monkeypatch.setattr(cls, "_gather_env_vars", _gather)
    monkeypatch.setattr(cls, "_prepare_venv", _prepare)
    # the identity decision comes FIRST in run(); resolve it so the
    # venv refusal is what this suite exercises (a fake letta entry).
    # Only the landlock module has the decision (the local sandbox
    # doesn't gate on uid).
    if hasattr(importlib.import_module(mod_name), "decide_server_identity"):
        import types as _types

        _pw = _types.SimpleNamespace(pw_uid=1000, pw_gid=1001)
        _mod = importlib.import_module(mod_name)
        monkeypatch.setattr(_mod, "decide_server_identity", lambda: ("root", _pw))
    try:
        asyncio.run(sbx.run())
    except Exception as e:
        return e
    return None


def test_rr4_landlock_refuses_use_venv(monkeypatch):
    helper = importlib.import_module("letta.services.helpers.tool_execution_helper")
    err = _run_sandbox(monkeypatch, "letta.services.tool_sandbox.landlock_sandbox.AsyncToolSandboxLandlock",
                       "get_landlock_config", use_venv=True)
    assert isinstance(err, helper.ToolVenvDisabledError), f"use_venv must be refused before any work: {err!r}"
    assert "use_venv is disabled in v0.16.41" in str(err)


def test_rr4_landlock_without_venv_proceeds(monkeypatch):
    err = _run_sandbox(monkeypatch, "letta.services.tool_sandbox.landlock_sandbox.AsyncToolSandboxLandlock",
                       "get_landlock_config", use_venv=False)
    assert isinstance(err, _Reached), f"a non-venv tool must get past the refusal: {err!r}"


def test_rr4_local_refuses_use_venv(monkeypatch):
    monkeypatch.setenv("LETTA_ALLOW_UNSANDBOXED", "true")  # the LOCAL executor's own opt-in
    helper = importlib.import_module("letta.services.helpers.tool_execution_helper")
    err = _run_sandbox(monkeypatch, "letta.services.tool_sandbox.local_sandbox.AsyncToolSandboxLocal",
                       "get_local_config", use_venv=True)
    assert isinstance(err, helper.ToolVenvDisabledError), f"use_venv must be refused: {err!r}"


def test_rr4_local_without_venv_proceeds(monkeypatch):
    monkeypatch.setenv("LETTA_ALLOW_UNSANDBOXED", "true")
    err = _run_sandbox(monkeypatch, "letta.services.tool_sandbox.local_sandbox.AsyncToolSandboxLocal",
                       "get_local_config", use_venv=False)
    assert isinstance(err, _Reached), err


def test_rr4_recreate_venv_route_refused(monkeypatch):
    routes = importlib.import_module("letta.server.rest_api.routers.v1.sandbox_configs")
    fastapi = importlib.import_module("fastapi")
    touched = []
    server = SimpleNamespace(user_manager=SimpleNamespace(get_actor_or_default_async=lambda **k: touched.append(1)))
    with pytest.raises(fastapi.HTTPException) as exc:
        asyncio.run(routes.force_recreate_local_sandbox_venv(server=server, headers=SimpleNamespace(actor_id=None)))
    assert exc.value.status_code == 400 and "use_venv is disabled" in str(exc.value.detail)
    assert touched == [], "the route must refuse before doing anything"


def test_rr4_startup_does_not_prepare_a_venv():
    import inspect

    server_mod = importlib.import_module("letta.server.server")
    assert not hasattr(server_mod, "prepare_local_sandbox"), (
        "startup must not import/run prepare_local_sandbox (it creates and fills a venv as the server user)")
    src = inspect.getsource(server_mod)
    assert "TOOL_VENV_DISABLED_MESSAGE" in src


@pytest.mark.parametrize("name", ["evil-1.0.tar.gz[x]", "foo.zip [x]", "foo.TGZ[a,b]"])
def test_rr4_archive_with_extras_refused(monkeypatch, name):
    helper = importlib.import_module("letta.services.helpers.tool_execution_helper")
    PipRequirement = importlib.import_module("letta.schemas.pip_requirement").PipRequirement
    LocalSandboxConfig = importlib.import_module("letta.schemas.sandbox_config").LocalSandboxConfig
    calls = []
    monkeypatch.setattr(helper, "run_subprocess", lambda cmd, env=None, fail_msg="": calls.append(list(cmd)))
    tool = SimpleNamespace(name="rr4_tool", pip_requirements=[PipRequirement(name=name)])
    with pytest.raises(ValueError, match="archive"):
        helper.install_pip_requirements_for_sandbox(LocalSandboxConfig(sandbox_dir="/tmp/rr4-sbx", use_venv=False),
                                                    env={}, tool=tool)
    assert calls == []
