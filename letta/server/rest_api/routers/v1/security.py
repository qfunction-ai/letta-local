"""API endpoints for the security audit log.

Read-only access to the security_events table. No write endpoints —
events are only added through the AuditLogger. The audit log is
append-only.
"""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from letta.server.rest_api.dependencies import HeaderParams, get_headers, get_letta_server
from letta.server.server import SyncServer

router = APIRouter(prefix="/security", tags=["security"])


class SecurityEventResponse(BaseModel):
    id: str = Field(..., description="Security event ID")
    agent_id: Optional[str] = Field(None, description="Agent ID (NULL for non-agent scopes)")
    organization_id: Optional[str] = Field(None, description="Organization ID (NULL for deployment-scope events)")
    step_id: Optional[str] = Field(None, description="Step ID (if applicable)")
    run_id: Optional[str] = Field(None, description="Run ID (if applicable)")
    event_type: str = Field(..., description="Event type (e.g. tool_executed, tool_denied)")
    event_data: Optional[dict] = Field(None, description="Event-type-specific data (JSON)")
    actor_id: Optional[str] = Field(None, description="Actor ID")
    principal_id: Optional[str] = Field(None, description="The API principal that made the request ('admin' or the application id)")
    idp_issuer: Optional[str] = Field(None, description="The identity provider's issuer URL (if identity-caused)")
    idp_subject: Optional[str] = Field(None, description="The identity provider's subject claim (if identity-caused)")
    scope: str = Field("agent", description="What the event is about: agent, organization, or deployment")
    created_at: Optional[datetime] = Field(None, description="Timestamp")


class SecurityEventListResponse(BaseModel):
    events: List[SecurityEventResponse] = Field(..., description="List of security events")
    count: int = Field(..., description="Number of events returned")


@router.get(
    "/events",
    response_model=SecurityEventListResponse,
    operation_id="list_security_events",
)
async def list_security_events(
    agent_id: Optional[str] = Query(None, description="Filter by agent ID"),
    event_type: Optional[str] = Query(None, description="Filter by event type"),
    principal_id: Optional[str] = Query(None, description="Filter by the causing principal ('admin' or the application id); the admin credential only"),
    since: Optional[datetime] = Query(None, description="Only return events after this timestamp"),
    until: Optional[datetime] = Query(None, description="Only return events before this timestamp"),
    limit: int = Query(100, description="Maximum number of events to return", ge=1, le=1000),
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    request: Request = None,
):
    """List security events from the audit log.

    Append-only, no write endpoints. Filter by agent_id, event_type,
    principal_id, since (timestamp), and until (timestamp). Results are
    ordered by created_at descending. An app sees only events in its
    own attached organizations; deployment-scope rows are
    deployment-wide and never appear in an organization listing. The
    admin credential sees everything (the organization filter lifts)
    and may filter by principal.
    """
    from sqlalchemy import desc, select

    from letta.orm.security_event import SecurityEvent
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)

    # the caller's principal decides the visibility: admin sees
    # everything (and may filter by principal); an app sees its own
    # organizations' events
    from letta.orm.app_security_managers import AppOrganizationManager

    principal = getattr(request.state, "principal", None) if request is not None else None

    org_scope = None
    if principal is not None and principal.kind == "admin":
        org_scope = None  # the admin sees everything
    elif principal is not None and principal.kind == "app":
        org_scope = [a.organization_id for a in await AppOrganizationManager().list_for_app(principal.app_id)]
        if principal_id is not None and principal_id != principal.app_id:
            # an app cannot filter for someone else's events
            raise HTTPException(status_code=403, detail="principal filtering is admin-only")
    else:
        org_scope = [actor.organization_id]

    async with db_registry.async_session() as session:
        stmt = select(SecurityEvent).order_by(desc(SecurityEvent.created_at)).limit(limit)

        if agent_id:
            stmt = stmt.where(SecurityEvent.agent_id == agent_id)
        if event_type:
            stmt = stmt.where(SecurityEvent.event_type == event_type)
        if principal_id is not None and org_scope is None:
            stmt = stmt.where(SecurityEvent.principal_id == principal_id)
        if since:
            stmt = stmt.where(SecurityEvent.created_at >= since)
        if until:
            stmt = stmt.where(SecurityEvent.created_at <= until)

        # the visibility scope; deployment-scope rows are
        # deployment-wide and never appear in an organization listing
        if org_scope is None:
            pass  # the admin credential: no organization restriction
        else:
            stmt = stmt.where(SecurityEvent.organization_id.in_(org_scope))
            stmt = stmt.where(SecurityEvent.scope != "deployment")

        result = await session.execute(stmt)
        events = result.scalars().all()

    return SecurityEventListResponse(
        events=[
            SecurityEventResponse(
                id=e.id,
                agent_id=e.agent_id,
                organization_id=e.organization_id,
                step_id=e.step_id,
                run_id=e.run_id,
                event_type=e.event_type,
                event_data=e.event_data,
                actor_id=e.actor_id,
                principal_id=e.principal_id,
                idp_issuer=e.idp_issuer,
                idp_subject=e.idp_subject,
                scope=e.scope,
                created_at=e.created_at,
            )
            for e in events
        ],
        count=len(events),
    )


@router.get(
    "/events/{event_id}",
    response_model=SecurityEventResponse,
    operation_id="get_security_event",
)
async def get_security_event(
    event_id: str,
    server: SyncServer = Depends(get_letta_server),
    headers: HeaderParams = Depends(get_headers),
    request: Request = None,
):
    """Get a single security event by ID."""
    from sqlalchemy import select

    from letta.orm.security_event import SecurityEvent
    from letta.server import db as _db_module

    db_registry = _db_module.db_registry

    actor = await server.user_manager.get_actor_or_default_async(actor_id=headers.actor_id)

    # the same visibility rule as the list route: the caller's principal
    # decides — the admin credential sees everything (including the
    # deployment-scope rows whose organization_id is NULL), an app sees
    # its organizations' events, a user is org-filtered
    from letta.orm.app_security_managers import AppOrganizationManager

    principal = getattr(request.state, "principal", None) if request is not None else None

    org_scope = None
    if principal is not None and principal.kind == "admin":
        org_scope = None  # the admin sees everything
    elif principal is not None and principal.kind == "app":
        org_scope = [a.organization_id for a in await AppOrganizationManager().list_for_app(principal.app_id)]
    else:
        org_scope = [actor.organization_id]

    async with db_registry.async_session() as session:
        stmt = select(SecurityEvent).where(SecurityEvent.id == event_id)
        if org_scope is None:
            pass  # the admin credential: no organization restriction
        else:
            stmt = stmt.where(SecurityEvent.organization_id.in_(org_scope))
            stmt = stmt.where(SecurityEvent.scope != "deployment")
        result = await session.execute(stmt)
        event = result.scalar_one_or_none()

    if event is None:
        raise HTTPException(status_code=404, detail=f"Security event {event_id} not found")

    return SecurityEventResponse(
        id=event.id,
        agent_id=event.agent_id,
        organization_id=event.organization_id,
        step_id=event.step_id,
        run_id=event.run_id,
        event_type=event.event_type,
        event_data=event.event_data,
        actor_id=event.actor_id,
        principal_id=event.principal_id,
        idp_issuer=event.idp_issuer,
        idp_subject=event.idp_subject,
        scope=event.scope,
        created_at=event.created_at,
    )
