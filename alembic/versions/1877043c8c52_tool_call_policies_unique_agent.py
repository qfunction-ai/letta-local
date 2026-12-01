"""tool_call_policies: one policy per agent (de-duplicate, then UNIQUE(agent_id))

v0.16.42 P0-3. The ORM declared agent_id unique, but no migration created the
constraint, so two concurrent policy saves for one agent could both insert. With
two rows, every read of that agent's policy raises (scalar_one_or_none): the
agent fails closed to deny-all, and the policy can't be read, saved or deleted
through the API.

This migration:
1. Locks the table against writes for the rest of the transaction.
2. Keeps one row per agent: the most recently written (updated_at, or
   created_at when updated_at is empty; then the latest created_at, then the
   highest id), which is what "last write wins" would have kept without the
   race.
3. Records each removed row in the audit trail (security_events) as a
   policy_updated event with method "migration_dedup". The event's "policy" is
   the policy in force afterwards (the kept row), as for every policy_updated
   event; the removed row's policy is under "removed_policy". So no deny rule is
   lost without a trace.
4. Adds the named constraint uq_tool_call_policies_agent_id.

Postgres only (the fork's security tables are Postgres-only); on any other
dialect it does nothing. The downgrade drops the constraint; removed duplicates
are not restored (they remain in security_events).

Revision ID: 1877043c8c52
Revises: b8c9d0e1f2a3
Create Date: 2026-12-01 10:00:00.000000

"""
import logging
from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "1877043c8c52"
down_revision: Union[str, None] = "b8c9d0e1f2a3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

CONSTRAINT = "uq_tool_call_policies_agent_id"

LOCK_SQL = "LOCK TABLE tool_call_policies IN SHARE ROW EXCLUSIVE MODE"

_RANKED = """
    SELECT id, agent_id, organization_id, policy, created_at, updated_at,
           row_number() OVER w AS rn,
           first_value(id) OVER w AS kept_id,
           first_value(policy) OVER w AS kept_policy
    FROM tool_call_policies
    WINDOW w AS (PARTITION BY agent_id
                 ORDER BY COALESCE(updated_at, created_at) DESC NULLS LAST, created_at DESC NULLS LAST, id DESC)
"""

COUNT_SQL = f"SELECT count(*), count(DISTINCT agent_id) FROM ({_RANKED}) r WHERE r.rn > 1"

ARCHIVE_SQL = f"""
INSERT INTO security_events (id, agent_id, organization_id, event_type, event_data, actor_id,
                             created_at, updated_at, is_deleted)
SELECT 'sevt-p03-' || r.id, r.agent_id, r.organization_id, 'policy_updated',
       json_build_object('method', 'migration_dedup',
                         'policy', r.kept_policy,
                         'kept_policy_id', r.kept_id,
                         'removed_policy_id', r.id,
                         'removed_policy', r.policy,
                         'removed_created_at', r.created_at,
                         'removed_updated_at', r.updated_at),
       NULL, now(), now(), FALSE
FROM ({_RANKED}) r
WHERE r.rn > 1
"""

DELETE_SQL = f"""
DELETE FROM tool_call_policies t
USING ({_RANKED}) r
WHERE t.id = r.id AND r.rn > 1
"""

log = logging.getLogger("alembic.runtime.migration")


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    op.execute(LOCK_SQL)
    rows, agents = bind.execute(sa.text(COUNT_SQL)).one()
    if rows:
        log.warning(
            "P0-3: %d duplicate tool_call_policies row(s) for %d agent(s): keeping the latest per agent; "
            "the removed rows are recorded in security_events (method migration_dedup)",
            rows,
            agents,
        )
        op.execute(ARCHIVE_SQL)
        op.execute(DELETE_SQL)
    op.create_unique_constraint(CONSTRAINT, "tool_call_policies", ["agent_id"])


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.drop_constraint(CONSTRAINT, "tool_call_policies", type_="unique")
