"""The health endpoint must survive a Landlock detection failure: GET
/v1/health is the Kubernetes liveness probe, and a 500 there means a
restart loop instead of a refusing server. RED before the try/except:
sandbox_type raised WrongKernelError straight through the handler."""

import pytest


@pytest.mark.asyncio
async def test_health_returns_ok_with_sandbox_enforced_false_on_detection_failure(monkeypatch):
    import letta.services.tool_sandbox._landlock_ctypes as LC
    from letta.settings import settings, tool_settings

    def _raise():
        raise LC.WrongKernelError("landlock_create_ruleset returned errno 22 (EINVAL)")

    monkeypatch.setattr("letta.services.tool_sandbox._landlock_detect.detect_landlock_abi", _raise)
    monkeypatch.setattr(tool_settings, "_landlock_available_cache", None)
    monkeypatch.setattr(tool_settings, "e2b_api_key", None)
    monkeypatch.setattr(
        type(tool_settings),
        "modal_sandbox_enabled",
        property(lambda self: False),
    )
    monkeypatch.setattr(
        "letta.security.server_credentials.get_registered_server_password", lambda: None
    )
    monkeypatch.setattr(settings, "encryption_key", "test-key-0123456789abcdef")
    monkeypatch.setattr(
        "letta.services.tool_sandbox.landlock_sandbox.reduced_isolation_opt_in_active",
        lambda: False,
    )
    monkeypatch.setenv("LETTA_ALLOW_UNSANDBOXED", "")

    from letta.server.rest_api.routers.v1.health import check_health

    health = await check_health()
    assert health.status == "ok"
    assert health.sandbox_enforced is False
