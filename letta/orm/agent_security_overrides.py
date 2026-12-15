"""ORM models for per-agent security overrides and per-tool network grants.

Nothing uses these at runtime yet; the schema round only creates them
(and carries existing opt-outs over). Each model carries exactly the
columns its migration creates — alembic check catches drift.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from letta.orm.app_principals import JsonOrJsonb
from letta.orm.base import Base


class AgentSecurityOverride(Base):
    """Provenance record of an explicit per-agent security opt-out."""

    __tablename__ = "agent_security_overrides"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('content_validation_off', 'loop_detection_off', 'budget_increase')",
            name="ck_agent_security_overrides_kind",
        ),
    )

    agent_id: Mapped[str] = mapped_column(String, primary_key=True, doc="The agent the override applies to.")
    kind: Mapped[str] = mapped_column(
        String,
        primary_key=True,
        doc="Which opt-out: 'content_validation_off', 'loop_detection_off', or 'budget_increase'.",
    )
    value: Mapped[Optional[dict]] = mapped_column(JsonOrJsonb, nullable=True, doc="Kind-specific value (e.g. the raised budget).")
    set_by: Mapped[str] = mapped_column(String, nullable=False, doc="Who set it: 'admin' or 'app:<id>'.")
    set_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), doc="When it was set."
    )


class ToolNetworkGrant(Base):
    """A per-tool grant allowing network egress. One row per tool."""

    __tablename__ = "tool_network_grants"

    tool_id: Mapped[str] = mapped_column(
        String, ForeignKey("tools.id", ondelete="CASCADE"), primary_key=True, doc="The tool the grant covers."
    )
    grant_hash: Mapped[str] = mapped_column(
        String, nullable=False, doc="SHA-256 over the canonical JSON of the tool's source, requirements, and type."
    )
    granted_by: Mapped[str] = mapped_column(String, nullable=False, doc="Who granted network access.")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), doc="When the grant was created."
    )
