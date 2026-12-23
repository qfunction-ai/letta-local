from typing import TYPE_CHECKING

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from letta import __version__
from letta.schemas.health import Health, Readiness
from letta.security.posture import derive_sandbox_enforced

if TYPE_CHECKING:
    pass

router = APIRouter(tags=["health"])

# States that should cause readiness to return 503 when enforcement is enabled.
_UNREADY_STATES = {"degraded", "manual_disable", "warming"}


@router.get("/health/", response_model=Health, operation_id="check_health")
async def check_health():
    """Liveness endpoint; returns 200 when process is responsive. Coarse
    booleans only since v0.16.44 — the sandbox/audit detail lives at
    GET /v1/admin/posture (admin credential)."""
    import os as _os

    from letta.security.server_credentials import get_registered_server_password, server_is_insecure
    from letta.services.tool_sandbox._landlock_ctypes import WrongKernelError
    from letta.services.tool_sandbox.landlock_sandbox import reduced_isolation_opt_in_active
    from letta.settings import settings, tool_settings

    allow_unsandboxed = _os.environ.get("LETTA_ALLOW_UNSANDBOXED", "").lower() in ("1", "true", "yes")
    reduced = reduced_isolation_opt_in_active()
    try:
        executor = tool_settings.sandbox_type.value
    except WrongKernelError:
        # A detection failure (wrong syscall numbers, an unexpected errno)
        # must not fail the LIVENESS probe: in Kubernetes a failing
        # liveness means a restart loop instead of a refusing server. The
        # health answer is still ok — but the sandbox is NOT enforced
        # (tool runs themselves still fail with the detection message).
        executor = None
    _, key_source = settings.resolved_encryption_key()

    return Health(
        version=__version__,
        status="ok",
        secure_mode=not server_is_insecure() and get_registered_server_password() != "",
        encryption=key_source != "none",
        sandbox_enforced=derive_sandbox_enforced(executor, allow_unsandboxed, reduced),
    )


@router.get("/ready/", response_model=Readiness, operation_id="check_readiness")
async def check_readiness():
    """Readiness endpoint gated by internal readiness state when enforcement is enabled."""
    from letta.settings import readiness_settings

    if not readiness_settings.enforcement_enabled:
        return Readiness(version=__version__, status="ok")

    from letta.monitoring.readiness_state import get_readiness_state

    state = get_readiness_state()

    # During drain we optionally return 503 so k8s stops new routing before termination.
    if state == "draining":
        if readiness_settings.drain_returns_503:
            return JSONResponse(status_code=503, content={"version": __version__, "status": "draining"})
        return Readiness(version=__version__, status="ok")

    if state in _UNREADY_STATES:
        return JSONResponse(status_code=503, content={"version": __version__, "status": state})

    return Health(version=__version__, status="ok")

