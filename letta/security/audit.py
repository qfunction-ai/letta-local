"""AuditLogger — writes security events to the security_events table.

Single append-only table that records every security-relevant event.
No updates, no deletes. The table is the source of truth for incident
reconstruction.

Creates its own session per call via db_registry.async_session().
Same pattern as ToolCallRecorder. A failed audit write must never
break the agent loop — all errors propagate to the caller, which
wraps the call in try/except.

The audit log is the timeline, not the data store. TOOL_EXECUTED
references the ToolCall record by ID — it does not duplicate tool
args, results, or duration. The ToolCall table answers "what did
this specific call do?" The audit log answers "what happened in
chronological order?" One source of truth per fact.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Optional
from uuid import uuid4

from letta.log import get_logger

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)


class SecurityEventType(str, Enum):
    """Security event types for the audit log.

    Only events that are actually emitted by the agent loop are listed
    here. Dead values have been removed — if you need a new event type,
    add it here AND wire it into the agent loop before shipping.
    """

    # Tool execution events
    TOOL_EXECUTED = "tool_executed"
    TOOL_DENIED = "tool_denied"
    # the provider-trace retention job's event — counts only
    # (the rows deleted, the cutoff, the window). No ids, no content.
    PROVIDER_TRACE_RETENTION = "provider_trace_retention"
    # old security events were deleted: how many, and up to which date
    SECURITY_EVENT_RETENTION = "security_event_retention"
    TOOL_APPROVAL_REQUESTED = "tool_approval_requested"
    # the answer: the event carries who gave it, and not the reason they wrote
    TOOL_APPROVAL_GRANTED = "tool_approval_granted"
    TOOL_APPROVAL_DENIED = "tool_approval_denied"

    # Canary events
    CANARY_DETECTED = "canary_detected"          # tool-call interception
    CANARY_OUTPUT_DETECTED = "canary_output_detected"  # assistant message redaction
    CANARY_OUTPUT_SUSPECTED = "canary_output_suspected"  # skeleton-tier audit-only match (v0.16.37 Part B)
    SECRET_DETECTED = "secret_detected"          # secret in tool args (policy AUDIT)
    INJECTION_DETECTED = "injection_detected"    # prompt injection in tool args (policy AUDIT)
    ARG_VALIDATION_FLAGGED = "arg_validation_flagged"  # tool-arg validator flagged a call in audit mode (log-and-continue, v0.16.44)
    HIDDEN_UNICODE_REMOVED = "hidden_unicode_removed"  # invisible/spoofable characters removed at a context or persistence seam
    POLICY_AUDIT_MATCHED = "policy_audit_matched"  # custom AUDIT rule matched (log-and-continue, v0.16.37)
    POLICY_UPDATED = "policy_updated"           # policy mutated via REST PUT/PATCH (v0.16.37)
    SLEEPTIME_GROUP_CREATED = "sleeptime_group_created"  # a sleeptime/voice_sleeptime group was created (defines the companion exemption set)
    SLEEPTIME_GROUP_MODIFIED = "sleeptime_group_modified"  # a sleeptime group's members or manager changed
    BLOCK_OWNER_SET = "block_owner_set"          # an operator assigned a block owner (the audited set-owner operation)
    BLOCK_OWNER_BACKFILLED_MULTI = "block_owner_backfilled_multi"  # migration backfill: a block ended with multiple non-companion agents attached

    # Agent output events
    MESSAGE_SENT = "message_sent"

    # Written only by migration c41f9e2a7b3d (v0.16.42), once per agent whose stored model
    # handle the migration re-pointed; nothing in the agent loop emits it.
    MODEL_ROUTE_MIGRATED = "model_route_migrated"

    # Deployment-key lifecycle: written by `letta deployment key-reset` (one
    # event per run that writes something, in the same transaction as the
    # reset's writes). Counts only — never a key, a value or a key-file path.
    ENCRYPTION_KEY_RESET = "encryption_key_reset"

    # Admin on the data plane: written at most once per hour per route
    # template when LETTA_ADMIN_DATA_PLANE=allow lets an admin credential
    # reach an app or app_no_user route (counts only: the route template).
    ADMIN_DATA_PLANE = "admin_data_plane"


# Tool classification: maps tool names to categories for audit event_data.
# Used by classify_tool() to add a tool_category field to tool_executed events.
MEMORY_WRITE_TOOLS = frozenset({
    "core_memory_append", "core_memory_replace", "memory_replace",
    "memory_insert", "memory_rethink", "memory_apply_patch",
})
MEMORY_READ_TOOLS = frozenset({
    "archival_memory_search", "conversation_search",
})
ARCHIVAL_WRITE_TOOLS = frozenset({
    "archival_memory_insert",
})
NETWORK_TOOLS = frozenset({
    "web_search", "fetch_webpage",
})


def classify_tool(tool_name: str) -> str | None:
    """Return tool_category string for audit event_data, or None for unclassified tools."""
    if tool_name in MEMORY_WRITE_TOOLS:
        return "memory_write"
    if tool_name in MEMORY_READ_TOOLS:
        return "memory_read"
    if tool_name in ARCHIVAL_WRITE_TOOLS:
        return "archival_write"
    if tool_name in NETWORK_TOOLS:
        return "network"
    return None


class AuditLogger:
    """Writes security events to the security_events table.

    Usage:
        logger = AuditLogger()
        await logger.log(
            agent_id=agent_id,
            organization_id=org_id,
            event_type=SecurityEventType.TOOL_EXECUTED,
            event_data={"tool_call_id": "toolcall-xxx"},
            step_id=step_id,
        )
    """

    def __init__(self):
        pass  # sessions created per-call

    async def log(
        self,
        agent_id: Optional[str] = None,
        organization_id: Optional[str] = None,
        event_type: str = "",
        event_data: Optional[dict] = None,
        step_id: Optional[str] = None,
        run_id: Optional[str] = None,
        actor_id: Optional[str] = None,
        scope: str = "agent",
        principal_id: Optional[str] = None,
        idp_issuer: Optional[str] = None,
        idp_subject: Optional[str] = None,
        principal_scope: Optional[str] = None,
        session: Optional["AsyncSession"] = None,
    ) -> None:
        """Persist a security event to the audit log.

        scope defaults to 'agent' (agent_id required by the database's
        scope-shape CHECK). 'organization' requires organization_id;
        'deployment' requires both agent_id and organization_id to be
        None — the event is about the deployment itself.

        event_type is required: a call that omits it raises ValueError
        rather than writing an untyped event.

        principal_scope records what the CAUSING principal was
        ('deployment' for admin, 'app' for an application principal,
        NULL when the event was not caused by an API call) — separate
        from `scope`, which records what the event is ABOUT.

        session: when given, the event is written into the caller's
        session and transaction (flushed, not committed) so the mutation
        and its event are atomic; when omitted, this call opens its own
        session.
        """
        if not event_type:
            raise ValueError("audit log: event_type is required")
        from letta.orm.security_event import SecurityEvent
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        event = SecurityEvent(
            id=f"sevt-{uuid4()}",
            agent_id=agent_id,
            organization_id=organization_id,
            step_id=step_id,
            run_id=run_id,
            event_type=event_type,
            event_data=event_data or {},
            actor_id=actor_id,
            principal_id=principal_id,
            principal_scope=principal_scope,
            idp_issuer=idp_issuer,
            idp_subject=idp_subject,
            scope=scope,
            created_at=datetime.now(timezone.utc),
        )

        if session is not None:
            session.add(event)
            await session.flush()
            return

        async with db_registry.async_session() as own:
            own.add(event)
            await own.flush()


# ---------------------------------------------------------------------------
# Audit write-failure counter (v0.16.37, review ). audit_log is
# fail-open by design (never raises, log at warning). The counter makes the
# failures VISIBLE without changing the fail-open semantics: deployers see
# a non-zero audit_write_failures in /health and know events are being lost.
# ---------------------------------------------------------------------------

_audit_write_failures = 0


def get_audit_write_failures() -> int:
    """Total audit events lost to write failures since process start."""
    return _audit_write_failures


# ---------------------------------------------------------------------------
# Audit helper functions — use these instead of calling audit_logger.log()
# directly. They handle try/except and event_data construction so callers
# don't have to repeat the same boilerplate.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Attribution:
    """Who caused an audit event, carried explicitly — never read from
    a context. `principal_id` is 'admin' or the app id; issuer/subject
    are the verified identity (or None); `principal_scope` is
    'deployment' (admin), 'app', or None for events with no API cause
    (startup, the CLI)."""

    principal_id: Optional[str]
    idp_issuer: Optional[str]
    idp_subject: Optional[str]
    principal_scope: Optional[str]


NO_API_PRINCIPAL = Attribution(principal_id=None, idp_issuer=None, idp_subject=None, principal_scope=None)
# reachable either way: module-level constant or class attribute
Attribution.NO_API_PRINCIPAL = NO_API_PRINCIPAL

# event types that log write failures at ERROR whatever their scope:
# authentication denials and admin management — losing one of those is
# never a warning-level loss
ERROR_ALWAYS_EVENT_TYPES = frozenset(
    {
        "tool_approval_granted",
        "tool_approval_denied",
        "auth_request_denied",
        "auth_request_denied_overflow",
        "auth_credential_refused",
        "auth_credential_refused_overflow",
        "admin.app.created",
        "admin.app.identity.set",
        "admin.app.identity.cleared",
        "admin.app.revoked",
        "admin.app.credential.created",
        "admin.app.credential.revoked",
        "admin.app.organization.attached",
        "admin.app.organization.detached",
    }
)


async def audit_log(
    audit_logger: AuditLogger,
    agent_id: Optional[str] = None,
    actor=None,
    event_type: str = "",
    event_data: Optional[dict] = None,
    step_id: str | None = None,
    run_id: str | None = None,
    label: str = "",
    actor_id: str | None = None,
    scope: str = "agent",
    *,
    attribution: Attribution,
    organization_id: str | None = None,
) -> None:
    """Write an audit log entry. Never raises — errors are logged and swallowed.

    This is the canonical way to write audit events. Prefer this over
    calling ``audit_logger.log()`` directly, which requires the caller
    to wrap the call in its own try/except.

    `attribution` is REQUIRED and keyword-only: who caused the event,
    carried explicitly (never read from a context). Sites with no API
    cause pass NO_API_PRINCIPAL.

    A failed deployment-scope write is logged at ERROR (deployment-wide
    events are rare and each one matters), as is a failure of an
    ERROR_ALWAYS event type (auth denials, admin management); other
    agent-scope failures keep today's WARNING behaviour. The ERROR line
    carries the event type, never the event data.
    """
    try:
        await audit_logger.log(
            agent_id=agent_id,
            organization_id=organization_id or (actor.organization_id if actor else None),
            event_type=event_type,
            event_data=event_data,
            step_id=step_id,
            run_id=run_id,
            actor_id=actor_id or (actor.id if actor else None),
            scope=scope,
            principal_id=attribution.principal_id,
            principal_scope=attribution.principal_scope,
            idp_issuer=attribution.idp_issuer,
            idp_subject=attribution.idp_subject,
        )
    except Exception as e:
        suffix = f" ({label})" if label else ""
        global _audit_write_failures
        _audit_write_failures += 1
        if scope == "deployment" or event_type in ERROR_ALWAYS_EVENT_TYPES:
            logger.error(f"Failed to write audit log (ERROR-class event): event_type={event_type}{suffix}: {e}")
        else:
            logger.warning(f"Failed to write audit log{suffix}: {e}")


def tool_denied_event(tool_name: str, reason: str) -> dict:
    """Build event_data for a tool_denied event with tool_category."""
    data = {"tool_name": tool_name, "reason": reason}
    cat = classify_tool(tool_name)
    if cat:
        data["tool_category"] = cat
    return data


def canary_detected_event(tool_name: str) -> dict:
    """Build event_data for a canary_detected event with tool_category."""
    data = {"tool_name": tool_name}
    cat = classify_tool(tool_name)
    if cat:
        data["tool_category"] = cat
    return data
