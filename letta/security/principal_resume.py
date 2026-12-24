"""The resume checks for background work.

Background work carries the principal that enqueued it ('admin',
'app:<id>', or NULL for legacy and system). When it resumes outside the
request, an app principal must still be active AND still have an
organization attached: a revoked or detached app stops the work. NULL
and 'admin' pass — they are the legacy and operator paths.

The verdict travels as an explicit value; the caller marks the work
failed with a neutral stop reason (no detail) and writes the
organization-scoped security event naming the app. The principal value
never travels through a contextvar.
"""

from typing import Optional

from letta.log import get_logger

logger = get_logger(__name__)

APP_PREFIX = "app:"


async def principal_allowed(principal_id: Optional[str], organization_id: Optional[str] = None) -> bool:
    """True when the work may resume: NULL or 'admin' always passes; an
    'app:<id>' principal passes only while the app row exists, is still
    active, and has at least one organization attached: this one, when
    the caller names it."""
    if not principal_id or principal_id == "admin":
        return True
    if not principal_id.startswith(APP_PREFIX):
        return True

    from letta.orm.app_security_managers import AppOrganizationManager, AppPrincipalManager

    app_id = principal_id[len(APP_PREFIX) :]
    app = await AppPrincipalManager().get(app_id)
    if app is None or app.status != "active":
        return False
    organizations = await AppOrganizationManager().list_for_app(app_id)
    if organization_id is not None:
        return any(an_organization.organization_id == organization_id for an_organization in organizations)
    return bool(organizations)


async def fail_run_for_refused_principal(run_manager, run_id: str, principal_id: str, organization_id: Optional[str], actor) -> None:
    """Mark a run failed with a neutral stop reason (no detail) and write
    the organization-scoped security event naming the app."""
    from letta.schemas.enums import RunStatus
    from letta.schemas.letta_stop_reason import StopReasonType
    from letta.schemas.run import RunUpdate

    await run_manager.update_run_by_id_async(
        run_id=run_id,
        update=RunUpdate(status=RunStatus.failed, stop_reason=StopReasonType.error),
        actor=actor,
    )
    await record_refused_principal(principal_id=principal_id, organization_id=organization_id, run_id=run_id)


async def record_refused_principal(principal_id: str, organization_id: Optional[str], run_id: Optional[str] = None) -> None:
    """Write the organization-scoped security event for refused background
    work. The event names the app by its
    id, as every other event does, and carries no detail."""
    from letta.security.audit import Attribution, AuditLogger, audit_log

    scope = "app" if principal_id and principal_id.startswith(APP_PREFIX) else ("deployment" if principal_id == "admin" else None)
    # audit_log never raises: a lost event must not turn the refusal into a pass
    await audit_log(
        AuditLogger(),
        organization_id=organization_id,
        event_type="background_work_principal_refused",
        event_data={"reason": "app_revoked_or_detached"},
        run_id=run_id,
        scope="organization",
        attribution=Attribution(principal_id=principal_id.removeprefix(APP_PREFIX) if principal_id else None, idp_issuer=None, idp_subject=None, principal_scope=scope),
    )


async def attribution_for_resume(principal_id: Optional[str], run_user):
    """Build the explicit Attribution for resumed work: runs and jobs
    carry `principal_id` ONLY ('admin' or 'app:<id>') — the issuer and
    subject are derived from the run's user row (the verified external
    mapping), never stored on the run. `run_user` is the run's linked
    user (or None)."""
    from letta.security.audit import Attribution

    if not principal_id:
        return Attribution.NO_API_PRINCIPAL
    if principal_id == "admin":
        return Attribution(principal_id="admin", idp_issuer=None, idp_subject=None, principal_scope="deployment")
    if not principal_id.startswith(APP_PREFIX):
        return Attribution.NO_API_PRINCIPAL
    issuer = getattr(run_user, "external_issuer", None) if run_user is not None else None
    subject = getattr(run_user, "external_subject", None) if run_user is not None else None
    if issuer and subject:
        return Attribution(principal_id=principal_id[len(APP_PREFIX):], idp_issuer=issuer, idp_subject=subject, principal_scope="app")
    return Attribution(principal_id=principal_id[len(APP_PREFIX):], idp_issuer=None, idp_subject=None, principal_scope="app")
