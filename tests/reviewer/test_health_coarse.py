"""v0.16.44: the public health body is the coarse set only —
status, version, secure_mode, encryption, sandbox_enforced — with the
sandbox/audit detail moved to GET /v1/admin/posture."""

import asyncio
import json

from letta.security.posture import derive_sandbox_enforced


def test_health_returns_exactly_the_coarse_set():
    from letta.server.rest_api.routers.v1.health import check_health

    result = asyncio.run(check_health())
    data = result.model_dump()
    assert set(data.keys()) == {"version", "status", "secure_mode", "encryption", "sandbox_enforced"}
    assert isinstance(data["secure_mode"], bool)
    assert isinstance(data["encryption"], bool)
    assert isinstance(data["sandbox_enforced"], bool)
    for moved in (
        "sandbox_executor",
        "allow_unsandboxed",
        "landlock_abi",
        "landlock_net_rules_enforced",
        "audit_write_failures",
        "sandbox_reduced_isolation",
    ):
        assert moved not in data


def test_sandbox_enforced_means_tools_run_isolated():
    """One case per input, plus the local executor: isolating executors
    with both opt-ins off are enforced; local is never enforced; either
    opt-in breaks it; and the kernel's network-rules support does not
    factor in (the flag it would otherwise read is absent from the
    derivation entirely)."""
    # every isolating executor, opt-ins off: enforced
    for executor in ("landlock", "e2b", "modal"):
        assert derive_sandbox_enforced(executor, False, False) is True, executor
    # the local executor is never enforced
    assert derive_sandbox_enforced("local", False, False) is False
    # either opt-in breaks enforcement
    assert derive_sandbox_enforced("landlock", True, False) is False
    assert derive_sandbox_enforced("landlock", False, True) is False
    assert derive_sandbox_enforced("e2b", True, False) is False
    assert derive_sandbox_enforced("modal", False, True) is False
    # none/unknown executors are not enforced
    assert derive_sandbox_enforced(None, False, False) is False
    assert derive_sandbox_enforced("unsandboxed", False, False) is False


def test_derivation_does_not_read_network_rules():
    """The kernel's Landlock network rules stay out of the public signal:
    the derivation signature has no parameter for them, so a kernel
    without them cannot flip sandbox_enforced."""
    import inspect

    params = inspect.signature(derive_sandbox_enforced).parameters
    assert list(params.keys()) == ["sandbox_executor", "allow_unsandboxed", "reduced_isolation"]


def test_ready_draining_returns_503_when_configured(monkeypatch):
    """Regression guard: the drain branch of /v1/ready/ keeps its
    behaviour — with drain_returns_503 the pod answers 503 so Kubernetes
    stops routing; without it, 200 ok."""
    import asyncio

    from fastapi.responses import JSONResponse

    from letta.server.rest_api.routers.v1.health import check_readiness
    from letta.settings import readiness_settings

    monkeypatch.setattr(readiness_settings, "enforcement_enabled", True, raising=False)

    import letta.monitoring.readiness_state as rs

    monkeypatch.setattr(rs, "get_readiness_state", lambda: "draining")

    monkeypatch.setattr(readiness_settings, "drain_returns_503", True, raising=False)
    result = asyncio.run(check_readiness())
    assert isinstance(result, JSONResponse)
    assert result.status_code == 503
    assert json.loads(result.body)["status"] == "draining"

    monkeypatch.setattr(readiness_settings, "drain_returns_503", False, raising=False)
    result = asyncio.run(check_readiness())
    assert result.status == "ok"


def test_ready_carries_no_security_booleans():
    """/v1/ready/ is probe-facing and credentialless: its body is
    status and version only — never the security booleans, not even
    defaulted to false."""
    from letta.server.rest_api.routers.v1.health import check_readiness
    from letta.schemas.health import Readiness

    result = asyncio.run(check_readiness())
    assert isinstance(result, Readiness)
    data = result.model_dump()
    assert set(data.keys()) == {"version", "status"}
    for forbidden in ("secure_mode", "encryption", "sandbox_enforced"):
        assert forbidden not in data
