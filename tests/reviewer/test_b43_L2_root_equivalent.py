"""L2: refuse root-equivalent sandbox identities.

`decide_server_identity()` must never hand back an identity that maps
to root:

- pw_uid == 0: the 'letta' entry maps to uid 0 — the switch would be a
  no-op and tools would run as root.
- pw_gid == 0: the root switch would put tools in group 0.
- reduced mode (the server IS the sandbox uid, no switch happens):
  tools inherit the server's egid and supplementary groups, so
  egid 0 or group 0 among the supplementary groups is refused.

Everything else is unchanged. The base (pre-L2) code returns before
any of these checks, so (a)-(e) fail against HEAD and (f) passes.
"""

import importlib
import os
from types import SimpleNamespace

import pytest


def _mod():
    return importlib.import_module("letta.services.tool_sandbox.landlock_sandbox")


def _gate(monkeypatch, euid, pw_uid, pw_gid, egid=1000, groups=(1000,), opt_in=False):
    m = _mod()
    import pwd as _pwd

    real = _pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=pw_uid, pw_gid=pw_gid)
        return real(name)

    monkeypatch.setattr(_pwd, "getpwnam", _fake)
    monkeypatch.setattr(os, "geteuid", lambda: euid)
    monkeypatch.setattr(os, "getegid", lambda: egid)
    monkeypatch.setattr(os, "getgroups", lambda: list(groups))
    if opt_in:
        monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    else:
        monkeypatch.delenv("LETTA_SANDBOX_REDUCED_ISOLATION", raising=False)
    return m.decide_server_identity()


def test_root_server_letta_uid_0_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="uid 0"):
        _gate(monkeypatch, euid=0, pw_uid=0, pw_gid=1000)


def test_root_server_letta_gid_0_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="group 0"):
        _gate(monkeypatch, euid=0, pw_uid=1000, pw_gid=0)


def test_nonroot_server_letta_uid_0_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="uid 0"):
        _gate(monkeypatch, euid=1000, pw_uid=0, pw_gid=1000)


def test_reduced_server_egid_0_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="group 0"):
        _gate(monkeypatch, euid=1000, pw_uid=1000, pw_gid=1000, egid=0, opt_in=True)


def test_reduced_server_group_0_supplementary_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="group 0"):
        _gate(monkeypatch, euid=1000, pw_uid=1000, pw_gid=1000, egid=1000, groups=(1000, 0), opt_in=True)


def test_root_server_healthy_letta_passes(monkeypatch):
    mode, pw = _gate(monkeypatch, euid=0, pw_uid=1000, pw_gid=1001)
    assert mode == "root"
    assert pw.pw_uid == 1000


def test_reduced_server_healthy_passes(monkeypatch):
    mode, pw = _gate(monkeypatch, euid=1000, pw_uid=1000, pw_gid=1000, egid=1000, groups=(1000,), opt_in=True)
    assert mode == "reduced"
    assert pw.pw_uid == 1000
