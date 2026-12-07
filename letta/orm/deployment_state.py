"""ORM model for deployment-wide state.

A tiny key/value table for deployment-wide settings that must survive
restarts and be readable from every process: feature gates, migration
markers, one-time flags. No organization scoping — one row per key for
the whole deployment.
"""

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Column, DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column

from letta.orm.base import CommonSqlalchemyMetaMixins


class DeploymentState(CommonSqlalchemyMetaMixins):
    """Deployment-wide key/value state. One row per key.

    Built on the meta mixin (not SqlalchemyBase) so there is no
    surrogate id column: the key itself is the primary key, and
    `set_if_absent`'s INSERT ... ON CONFLICT targets that natural key.
    """

    __tablename__ = "deployment_state"

    key: Mapped[str] = mapped_column(String, primary_key=True, doc="The state key (e.g. a feature-gate name).")
    value: Mapped[str] = mapped_column(String, nullable=False, doc="The state value.")
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), server_onupdate=func.now(), doc="When the row was last written."
    )


class DeploymentStateManager:
    """Reads and writes deployment_state rows.

    Sessions are created per call via db_registry.async_session(), the
    same pattern as AuditLogger. `set_if_absent` is the one-time-flag
    primitive: it writes only when the key does not exist and reports
    whether this call was the one that created it.
    """

    async def get(self, key: str) -> Optional[str]:
        from letta.server.db import db_registry
        from sqlalchemy import select

        async with db_registry.async_session() as session:
            row = await session.get(DeploymentState, key)
            return row.value if row else None

    async def set(self, key: str, value: str) -> None:
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = await session.get(DeploymentState, key)
            if row:
                row.value = value
                row.updated_at = datetime.now(timezone.utc)
            else:
                session.add(DeploymentState(key=key, value=value))
            await session.flush()

    async def set_if_absent(self, key: str, value: str) -> bool:
        """Insert the row only if the key is absent.

        Returns True when this call created the row, False when the key
        already existed (the stored value is not overwritten). Uses
        INSERT ... ON CONFLICT DO NOTHING so two processes racing on the
        same key yield exactly one creator.
        """
        from letta.server.db import db_registry
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        async with db_registry.async_session() as session:
            stmt = pg_insert(DeploymentState).values(key=key, value=value).on_conflict_do_nothing(index_elements=["key"])
            result = await session.execute(stmt)
            await session.flush()
            return bool(result.rowcount)
