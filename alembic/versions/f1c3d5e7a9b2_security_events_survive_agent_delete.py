"""Security events survive deleting their agent (v0.16.43 data-safety DS-2)

security_events.agent_id and security_events.step_id were foreign keys with ON DELETE CASCADE (a9b8c7d6e5f4,
b8c9d0e1f2a3), so deleting an agent or its steps deleted its audit trail: every denial, approval, canary and
migration record (review finding A-7). The audit table is append-only by design, so the two foreign keys are
dropped. Events keep the agent and step ids after the agent is deleted; organization_id keeps its foreign key.

Postgres only (the constraint names are Postgres defaults); on any other dialect it does nothing. The downgrade
re-adds both keys with ON DELETE CASCADE as NOT VALID, because events of deleted agents may now exist.

Revision ID: f1c3d5e7a9b2
Revises: e7d1a3b5c9f2
Create Date: 2026-12-01
"""

from typing import Sequence, Union

from alembic import op

revision: str = "f1c3d5e7a9b2"
down_revision: Union[str, None] = "e7d1a3b5c9f2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("ALTER TABLE security_events DROP CONSTRAINT IF EXISTS security_events_agent_id_fkey")
    op.execute("ALTER TABLE security_events DROP CONSTRAINT IF EXISTS security_events_step_id_fkey")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute(
        "ALTER TABLE security_events ADD CONSTRAINT security_events_agent_id_fkey "
        "FOREIGN KEY (agent_id) REFERENCES agents (id) ON DELETE CASCADE NOT VALID"
    )
    op.execute(
        "ALTER TABLE security_events ADD CONSTRAINT security_events_step_id_fkey "
        "FOREIGN KEY (step_id) REFERENCES steps (id) ON DELETE CASCADE NOT VALID"
    )
