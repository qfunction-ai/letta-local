"""The identity decision through run(): the gate fires BEFORE any
chown/write; the reduced mode probes as itself (no setpriv) and reaches
the exec; root runs the setpriv probe and applies the switch."""

import asyncio
import importlib
import os
from types import SimpleNamespace

import pytest


def _mod():
    return importlib.import_module("letta.services.tool_sandbox.landlock_sandbox")


class _FakeProc:
    returncode = 0

    async def communicate(self, input=None):
        return (b"", b"")


def _run_full(monkeypatch, tmp_path, euid, sandbox_uid, opt_in, observed=None):
    observed = observed if observed is not None else {"chowns": 0, "probe_argv": None, "probe_reads": 0, "exec_kwargs": None}
    """Drive run() with the filesystem and exec patched. Returns
    (result_or_None, observed) where observed collects what ran:
    chowns, probe argv, exec kwargs, probe opens."""
    m = _mod()
    import pwd as _pwd

    real = _pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=sandbox_uid, pw_gid=sandbox_uid + 1)
        return real(name)

    monkeypatch.setattr(_pwd, "getpwnam", _fake)
    monkeypatch.setattr(os, "geteuid", lambda: euid)
    # the reduced-mode group-0 refusal reads the REAL egid/groups; as
    # root they would be 0/[0,...] — patch both to non-zero values so
    # the test drives the reduced path, not the group refusal
    monkeypatch.setattr(os, "getegid", lambda: 1000)
    monkeypatch.setattr(os, "getgroups", lambda: [1000])
    if opt_in:
        monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    else:
        monkeypatch.delenv("LETTA_SANDBOX_REDUCED_ISOLATION", raising=False)

    # the config manager + config
    class _LandlockCfg:
        """Any attribute not set below reads as [] / None / False."""

        sandbox_dir = str(tmp_path / "sbx")
        use_venv = False

        def fingerprint(self):
            return "test-fp"

        def __getattr__(self, name):
            if name == "timeout":
                return 10
            if name in ("blocked_syscalls",):
                return []
            if name.startswith("allow_"):
                return False
            if name in ("allowed_tcp_connect_ports",):
                return []
            return []

    lc_cfg = _LandlockCfg()
    sbx = SimpleNamespace(id="sbx-1", get_landlock_config=lambda: lc_cfg, fingerprint=lambda: "test-fp")

    class _SbxMgr:
        async def get_or_create_default_sandbox_config_async(self, sandbox_type, actor):
            return sbx

    # mkdtemp into tmp_path; mkstemp works natively there
    def _fake_mkdtemp(dir=None, prefix=None):
        import pathlib as _pl

        _d = _pl.Path(tmp_path) / "exec-t"
        _d.mkdir(parents=True, exist_ok=True)
        return str(_d)

    monkeypatch.setattr(m.tempfile, "mkdtemp", _fake_mkdtemp)

    import subprocess as _subprocess

    def _fake_run(argv, **kwargs):
        observed["probe_argv"] = list(argv)
        r = SimpleNamespace(returncode=0, stderr=b"")
        return r

    monkeypatch.setattr(_subprocess, "run", _fake_run)

    def _fake_fchown(fd, uid, gid):
        # count only — a real fchown as the patched root (uid 0) would hit
        # the real EPERM on macOS (the underlying fd belongs to uid 501)
        observed["chowns"] += 1
        return None

    monkeypatch.setattr(os, "fchown", _fake_fchown)

    def _fake_chown(path, uid, gid):
        # count/noop like fchown (the real chown to uid 1000 from the real
        # uid 501 hits EPERM on macOS; the probe's setpriv run is faked)
        return None

    monkeypatch.setattr(os, "chown", _fake_chown)

    import builtins as _builtins

    _real_open = _builtins.open

    def _fake_open(file, mode="r", *a, **k):
        if str(file).endswith(".uid_probe"):
            observed["probe_reads"] += 1
        return _real_open(file, mode, *a, **k)

    monkeypatch.setattr("builtins.open", _fake_open)

    async def _fake_exec(*args, **kwargs):
        observed["exec_kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    # the tool env gathering: minimal (no DB)
    async def _fake_gather(*args, **kwargs):
        return {}

    monkeypatch.setattr(m.AsyncToolSandboxLandlock, "_gather_env_vars", _fake_gather)

    async def _fake_script(*args, **kwargs):
        return "print('hi')"

    monkeypatch.setattr(m.AsyncToolSandboxLandlock, "generate_execution_script", _fake_script)

    lc = m.AsyncToolSandboxLandlock.__new__(m.AsyncToolSandboxLandlock)
    lc.provided_sandbox_config = sbx
    lc.user = None
    lc.tool_name = "t"
    m.AsyncToolSandboxLandlock._traversal_probe_passed = False

    lc.agent_id = None
    lc._sandbox_config_manager = _SbxMgr()
    try:
        result = asyncio.run(lc.run())
    except RuntimeError as exc:
        exc.observed = observed
        raise
    return result, observed


def _identity(euid, sandbox_uid):
    """The decision function directly (root/reduced/refusal)."""
    m = _mod()
    import pwd as _pwd

    real = _pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=sandbox_uid, pw_gid=sandbox_uid + 1)
        return real(name)

    _pwd.getpwnam = _fake
    e = os.geteuid
    os.geteuid = lambda: euid
    # the reduced decision reads the REAL egid/groups — patch to non-zero
    # values so the test drives the reduced path as a non-root member
    eg = os.getegid
    os.getegid = lambda: 1000
    groups = os.getgroups
    os.getgroups = lambda: [1000]
    try:
        return m.decide_server_identity()
    finally:
        _pwd.getpwnam = real
        os.geteuid = e
        os.getegid = eg
        os.getgroups = groups


def test_root_decision(monkeypatch):
    mode, _ = _identity(euid=0, sandbox_uid=1000)
    assert mode == "root"


def test_reduced_decision(monkeypatch):
    monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    mode, _ = _identity(euid=1000, sandbox_uid=1000)
    assert mode == "reduced"


def test_reduced_refused_without_opt_in(monkeypatch):
    monkeypatch.delenv("LETTA_SANDBOX_REDUCED_ISOLATION", raising=False)
    with pytest.raises(RuntimeError) as exc:
        _identity(euid=1000, sandbox_uid=1000)
    assert "running as the sandbox uid" in str(exc.value)


def test_different_uid_refused(monkeypatch):
    monkeypatch.delenv("LETTA_SANDBOX_REDUCED_ISOLATION", raising=False)
    with pytest.raises(RuntimeError) as exc:
        _identity(euid=1001, sandbox_uid=1000)
    assert "neither root nor the sandbox uid" in str(exc.value)
    monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    with pytest.raises(RuntimeError) as exc:
        _identity(euid=1001, sandbox_uid=1000)
    assert "neither root nor the sandbox uid" in str(exc.value)


def test_run_reduced_reaches_exec_no_setpriv(monkeypatch, tmp_path):
    """(b) with the opt-in: run() reaches the exec; the probe read the
    file as itself (no setpriv argv recorded); no refusal."""
    _result, observed = _run_full(monkeypatch, tmp_path, euid=1000, sandbox_uid=1000, opt_in=True)
    assert observed["exec_kwargs"] is not None, "the exec never ran"
    assert observed["probe_argv"] is None, "the reduced probe must not spawn setpriv"
    assert observed["probe_reads"] >= 1, "the reduced probe must read the probe file as itself"


def test_run_reduced_refused_before_chown(monkeypatch, tmp_path):
    """(b) without the opt-in: run() gets the named refusal BEFORE any
    chown (observed chown count stays 0)."""
    observed = {"chowns": 0, "probe_argv": None, "probe_reads": 0, "exec_kwargs": None}
    with pytest.raises(RuntimeError) as exc:
        _run_full(monkeypatch, tmp_path, euid=1000, sandbox_uid=1000, opt_in=False, observed=observed)
    msg = str(exc.value)
    assert "running as the sandbox uid" in msg
    assert observed["chowns"] == 0, f"chowns ran before the refusal: {observed['chowns']}"
    assert observed["exec_kwargs"] is None


def test_run_different_uid_refused_with_opt_in(monkeypatch, tmp_path):
    """(c) a different non-root uid WITH the opt-in: the named refusal,
    before any chown."""
    observed = {"chowns": 0, "probe_argv": None, "probe_reads": 0, "exec_kwargs": None}
    with pytest.raises(RuntimeError) as exc:
        _run_full(monkeypatch, tmp_path, euid=1001, sandbox_uid=1000, opt_in=True, observed=observed)
    msg = str(exc.value)
    assert "neither root nor the sandbox uid" in msg
    assert observed["chowns"] == 0
    assert observed["exec_kwargs"] is None


def test_run_different_uid_refused_without_opt_in(monkeypatch, tmp_path):
    """(c) without the opt-in: the same named refusal."""
    observed = {"chowns": 0, "probe_argv": None, "probe_reads": 0, "exec_kwargs": None}
    with pytest.raises(RuntimeError) as exc:
        _run_full(monkeypatch, tmp_path, euid=1001, sandbox_uid=1000, opt_in=False, observed=observed)
    assert "neither root nor the sandbox uid" in str(exc.value)
    assert observed["chowns"] == 0


def test_run_root_runs_setpriv_probe_and_switch(monkeypatch, tmp_path):
    """root: the setpriv probe argv is recorded; the exec carries the uid
    switch."""
    _result, observed = _run_full(monkeypatch, tmp_path, euid=0, sandbox_uid=1000, opt_in=False)
    assert observed["exec_kwargs"] is not None
    assert observed["probe_argv"] is not None and "setpriv" in observed["probe_argv"][0]
    kwargs = observed["exec_kwargs"]
    assert kwargs.get("user") == 1000
    assert kwargs.get("group") == 1001
    assert kwargs.get("extra_groups") == []
