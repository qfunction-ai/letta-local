"""The health payload reports the reduced-isolation mode honestly (the
v0.16.37 A5 precedent): sandbox_reduced_isolation is True only when the
server uid equals the sandbox uid AND LETTA_SANDBOX_REDUCED_ISOLATION is
set."""

import importlib
import os
import pwd
from types import SimpleNamespace


def _health():
    import letta.schemas.health as health_schema

    return health_schema


def test_health_schema_hands_the_field_to_posture():
    """: the field moved from the public health schema to the admin
    posture — health no longer carries it, posture must."""
    schema = _health()
    assert "sandbox_reduced_isolation" not in schema.Health.model_fields

    from letta.schemas.admin_posture import AdminPosture

    assert "sandbox_reduced_isolation" in AdminPosture.model_fields


def test_reduced_isolation_opt_in_active_reflects_env_and_uid(monkeypatch):
    m = importlib.import_module("letta.services.tool_sandbox.landlock_sandbox")
    real = pwd.getpwnam

    def _fake(name):
        if name == "letta":
            return SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid())
        return real(name)

    monkeypatch.setattr(pwd, "getpwnam", _fake)
    monkeypatch.delenv("LETTA_SANDBOX_REDUCED_ISOLATION", raising=False)
    assert m.reduced_isolation_opt_in_active() is False
    monkeypatch.setenv("LETTA_SANDBOX_REDUCED_ISOLATION", "1")
    assert m.reduced_isolation_opt_in_active() is True
    # a different server uid (the classic root case) is NOT reduced isolation
    monkeypatch.setattr(pwd, "getpwnam", lambda n: SimpleNamespace(pw_uid=os.getuid() + 4242, pw_gid=os.getgid() + 4242))
    assert m.reduced_isolation_opt_in_active() is False
