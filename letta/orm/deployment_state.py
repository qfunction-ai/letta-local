"""ORM model for deployment-wide state.

A tiny key/value table for deployment-wide settings that must survive
restarts and be readable from every process: feature gates, migration
markers, one-time flags. No organization scoping — one row per key for
the whole deployment.

Built on the plain declarative Base with exactly the three columns the
migration creates (key/value/updated_at): alembic check compares the
model against the migration, so the model carries nothing extra and
updated_at is NOT NULL to match. Row-level updated_at maintenance lives
in the manager's set(), not in an ORM onupdate hook.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column

from letta.orm.base import Base


class DeploymentState(Base):
    """Deployment-wide key/value state. One row per key."""

    __tablename__ = "deployment_state"

    key: Mapped[str] = mapped_column(String, primary_key=True, doc="The state key (e.g. a feature-gate name).")
    value: Mapped[str] = mapped_column(String, nullable=False, doc="The state value.")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        doc="When the row was last written (maintained by the manager's set()).",
    )


class DeploymentStateManager:
    """Reads and writes deployment_state rows.

    Sessions are created per call via db_registry.async_session(), the
    same pattern as AuditLogger. `set_if_absent` is the one-time-flag
    primitive: it writes only when the key does not exist and reports
    whether this call was the one that created it.
    """

    async def get(self, key: str) -> Optional[str]:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        async with db_registry.async_session() as session:
            row = await session.get(DeploymentState, key)
            return row.value if row else None

    async def set(self, key: str, value: str, session=None) -> None:
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        if session is not None:
            stmt = (
                pg_insert(DeploymentState)
                .values(key=key, value=value, updated_at=func.now())
                .on_conflict_do_update(index_elements=["key"], set_={"value": value, "updated_at": func.now()})
            )
            await session.execute(stmt)
            await session.flush()
            return

        async with db_registry.async_session() as own:
            stmt = (
                pg_insert(DeploymentState)
                .values(key=key, value=value, updated_at=func.now())
                .on_conflict_do_update(index_elements=["key"], set_={"value": value, "updated_at": func.now()})
            )
            await own.execute(stmt)
            await own.flush()

    async def set_if_absent(self, key: str, value: str) -> bool:
        """Insert the row only if the key is absent.

        Returns True when this call created the row, False when the key
        already existed (the stored value is not overwritten). Uses
        INSERT ... ON CONFLICT DO NOTHING so two processes racing on the
        same key yield exactly one creator.
        """
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        async with db_registry.async_session() as session:
            stmt = pg_insert(DeploymentState).values(key=key, value=value, updated_at=func.now()).on_conflict_do_nothing(index_elements=["key"])
            result = await session.execute(stmt)
            await session.flush()
            return bool(result.rowcount)
