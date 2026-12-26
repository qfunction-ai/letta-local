from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from letta.orm.sqlalchemy_base import SqlalchemyBase


class SecurityEventRetentionState(SqlalchemyBase):
    """One row: up to which date old security events have been deleted (letta/jobs/security_event_retention.py)."""

    __tablename__ = "security_event_retention_state"
    THE_ONE = "security-event-retention"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=THE_ONE)
    deleted_before: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, doc="Older events have been deleted.")
