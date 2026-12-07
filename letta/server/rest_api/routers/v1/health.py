from typing import TYPE_CHECKING

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from letta import __version__
from letta.schemas.health import Health

if TYPE_CHECKING:
    pass

router = APIRouter(tags=["health"])

# States that should cause readiness to return 503 when enforcement is enabled.
_UNREADY_STATES = {"degraded", "manual_disable", "warming"}


@router.get("/health/", response_model=Health, operation_id="check_health")
async def check_health():
    """Liveness endpoint; returns 200 when process is responsive."""
    import os as _os
    from letta.security.audit import get_audit_write_failures
    from letta.settings import tool_settings
    from letta.services.tool_sandbox._landlock_detect import detect_sandbox_health

    sandbox = detect_sandbox_health()
    from letta.settings import settings as _settings

    allow_unsandboxed = _os.environ.get("LETTA_ALLOW_UNSANDBOXED", "").lower() in ("1", "true", "yes")
    from letta.services.tool_sandbox.landlock_sandbox import reduced_isolation_opt_in_active

    return Health(
        version=__version__,
        status="ok",
        landlock_abi=sandbox["landlock_abi"],
        landlock_net_rules_enforced=sandbox["landlock_net_rules_enforced"],
        audit_write_failures=get_audit_write_failures(),
        sandbox_executor=tool_settings.sandbox_type.value,
        allow_unsandboxed=allow_unsandboxed,
        sandbox_reduced_isolation=reduced_isolation_opt_in_active(),
    )


@router.get("/ready/", response_model=Health, operation_id="check_readiness")
async def check_readiness():
    """Readiness endpoint gated by internal readiness state when enforcement is enabled."""
    from letta.settings import readiness_settings

    if not readiness_settings.enforcement_enabled:
        return Health(version=__version__, status="ok")

    from letta.monitoring.readiness_state import get_readiness_state

    state = get_readiness_state()

    # During drain we optionally return 503 so k8s stops new routing before termination.
    if state == "draining":
        if readiness_settings.drain_returns_503:
            return JSONResponse(status_code=503, content={"version": __version__, "status": "draining"})
        return Health(version=__version__, status="ok")

    if state in _UNREADY_STATES:
        return JSONResponse(status_code=503, content={"version": __version__, "status": state})

    return Health(version=__version__, status="ok")
