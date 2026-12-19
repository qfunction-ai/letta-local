import datetime
from typing import Optional

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from letta.orm.sqlalchemy_base import SqlalchemyBase


class ProviderTraceRetentionLock(SqlalchemyBase):
    """The provider-trace retention's lock row (the SQLite guard).

    SQLite has no advisory locks, so the guard is a row with a unique
    id: the INSERT is the lock, and only one worker can win it. The row
    carries an expiry, so a worker that dies mid-purge does not hold it
    forever, and a HOLDER (a per-process id), so the leader renews
    only its own row and gives up the leadership if it lost it.

    On Postgres the retention uses a session-scoped advisory lock
    instead; this table exists for the SQLite path.

    The base mixin's columns (created_at, updated_at, is_deleted and
    the two attribution ids) come with the table — the migration
    creates them, so `alembic check` reports no drift.
    """

    __tablename__ = "provider_trace_retention_lock"

    id: Mapped[str] = mapped_column(String, primary_key=True, doc="The lock row's id (a constant)")
    holder: Mapped[Optional[str]] = mapped_column(
        String, nullable=True, doc="The per-process id of the worker that holds the lock"
    )
    acquired_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, doc="When the lock was taken"
    )
    expires_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, doc="When the lock expires (a dead worker's row is taken over)"
    )
