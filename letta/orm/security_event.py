"""ORM model for security events (audit log)."""

import uuid
from typing import Optional

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, JSON, String, func
from sqlalchemy.orm import Mapped, mapped_column

from letta.orm.sqlalchemy_base import SqlalchemyBase


class SecurityEvent(SqlalchemyBase):
    """Append-only security event record for the audit log.

    No updates, no deletes. The table is the source of truth for
    incident reconstruction. The audit log is the timeline, not the
    data store — TOOL_EXECUTED events reference the ToolCall record
    by ID rather than duplicating tool args, results, or duration.
    """

    __table_args__ = (
        CheckConstraint(
            "scope IN ('agent', 'organization', 'deployment')",
            name="ck_security_events_scope_value",
        ),
        CheckConstraint(
            "(scope = 'agent' AND agent_id IS NOT NULL)"
            " OR (scope = 'organization' AND organization_id IS NOT NULL)"
            " OR (scope = 'deployment' AND agent_id IS NULL AND organization_id IS NULL)",
            name="ck_security_events_scope_shape",
        ),
    )

    __tablename__ = "security_events"

    id: Mapped[str] = mapped_column(
        String, primary_key=True, default=lambda: f"sevt-{uuid.uuid4()}"
    )
    # v0.16.43 DS-2 (review A-7): no foreign key, so the event outlives a deleted agent (and its steps).
    # v0.16.44: agent_id and organization_id are nullable — events with no agent (admin actions,
    # authentication failures) and deployment-wide events exist; `scope` records what the row is about.
    agent_id: Mapped[Optional[str]] = mapped_column(
        String, index=True, nullable=True, doc="The agent that produced this event (kept after the agent is deleted; NULL for non-agent scopes)."
    )
    organization_id: Mapped[Optional[str]] = mapped_column(
        String, ForeignKey("organizations.id"), nullable=True, doc="The organization ID (NULL for deployment-scope events)."
    )
    step_id: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="The step this event occurred during (if applicable; kept after the step is deleted)."
    )
    run_id: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="The run ID this event occurred during (if applicable)."
    )
    event_type: Mapped[str] = mapped_column(
        String, index=True, doc="SecurityEventType value (e.g. tool_executed, tool_denied)."
    )
    event_data: Mapped[Optional[dict]] = mapped_column(
        JSON, nullable=True, doc="Event-type-specific data (JSON blob)."
    )
    actor_id: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="ID of the user or agent that triggered the event."
    )
    principal_id: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="The API principal that made the request ('admin' or the application id) for events caused by an API call."
    )
    principal_scope: Mapped[Optional[str]] = mapped_column(
        String,
        nullable=True,
        doc="The scope of the principal that caused this event: 'deployment' (admin), 'app', or NULL when the event was not caused by an API call.",
    )
    idp_issuer: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="The identity provider's issuer URL for identity-caused events."
    )
    idp_subject: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="The identity provider's subject claim for identity-caused events."
    )
    scope: Mapped[str] = mapped_column(
        String,
        nullable=False,
        server_default="agent",
        doc="What the event is about: 'agent' (agent_id required), 'organization' (organization_id required), "
        "or 'deployment' (both NULL; the event is about the whole deployment).",
    )
    created_at: Mapped[Optional[object]] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True, doc="Timestamp when the event was recorded."
    )
