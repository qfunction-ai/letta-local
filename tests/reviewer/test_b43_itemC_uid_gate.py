"""The uid gate covers every non-root server: running AS the sandbox uid
is the reduced-isolation mode (refuse unless opted in); running as any
OTHER non-root uid is refused ALWAYS — the opt-in does not cover it."""

import importlib
import os
from types import SimpleNamespace


def _mod():
    return importlib.import_module("letta.services.tool_sandbox.landlock_sandbox")


class _FakeProc:
    returncode = 0

    async def communicate(self, input=None):
        return (b"", b"")


# NOTE: the identity REFUSALS ((b) without opt-in, (c) with/without
# opt-in, the OpenShift arbitrary uid) are covered at the decision level
# in test_b43_itemC_run_identity.py — the exec stage no longer re-decides
# (the decision is made in run() and passed in), so there is nothing to
# assert here.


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
