"""add block owner_agent_id and owner_cleared_at

Revision ID: b4e5f6a7c8d9
Revises: a7f3c9d2e5b8
Create Date: 2026-12-18

Block ownership for the single-owner tool-write model:
- owner_agent_id: the agent whose tool calls may write the block
  (NULL until first attach or backfill; cleared by agent deletion).
- owner_cleared_at: set when the owning agent is deleted — the block
  stays ownerless for tool writes until an operator assigns a new
  owner; the reconciliation pass never touches marked blocks.

The backfill assigns owners by structure, in order:
1. the block is attached via a sleeptime/voice_sleeptime group
   -> the group's manager_agent_id (the foreground agent);
2. a single attachment -> that agent; a conversation's own copy, which
   is attached to no agent -> the conversation's agent;
3. a group-shared block (groups_blocks) -> the group's manager;
4. otherwise the oldest agents.created_at (agent_id as tiebreak).
Deleted and cross-organization agents are excluded.

One security event is emitted per backfilled block that ends with more
than one non-companion agent attached.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b4e5f6a7c8d9"
down_revision: Union[str, None] = "a7f3c9d2e5b8"
branch_labels = None
depends_on = None
def _emit_owner_backfill_events(session, block_id: str, organization_id: str, agent_count: int) -> None:
    """One audit row per block that ends with more than one
    non-companion agent attached: those agents lose tool writes. The
    row is written the way the runtime audit logger writes it — into
    security_events (event_data JSON), carrying the block's
    organization; scope 'organization' (the shape constraint pairs the
    carried organization with a NULL agent), principal_scope NULL
    because no API principal caused a backfill."""
    import json

    session.execute(
        sa.text(
            """
            INSERT INTO security_events
                (id, agent_id, organization_id, event_type, event_data, actor_id, principal_id, principal_scope, scope, created_at)
            VALUES
                (:id, NULL, :organization_id, :event_type, :event_data, NULL, NULL, NULL, 'organization', :created_at)
            """
        ),
        {
            "id": f"sevt-{uuid.uuid4()}",
            "organization_id": organization_id,
            "event_type": "block_owner_backfilled_multi",
            "event_data": json.dumps(
                {
                    "block_id": block_id,
                    "non_companion_count": agent_count,
                    "reason": "migration backfill: more than one non-companion agent attached; tool writes limited to the backfilled owner",
                }
            ),
            "created_at": datetime.now(timezone.utc),
        },
    )


def upgrade() -> None:
    conn = op.get_bind()

    op.add_column("block", sa.Column("owner_agent_id", sa.String(), sa.ForeignKey("agents.id", ondelete="RESTRICT"), nullable=True))
    op.add_column("block", sa.Column("owner_cleared_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_block_owner_agent_id", "block", ["owner_agent_id"])

    session = sa.orm.Session(bind=conn)

    def _q(sql, **params):
        return session.execute(sa.text(sql), params).fetchall()

    # candidates by structural rule, evaluated in order
    owned: dict[str, str] = {}
    multi: list = []

    blocks = _q("SELECT id, organization_id FROM block")
    for (block_id, org_id) in blocks:
        owner = None
        attached = _q(
            """
            SELECT ba.agent_id, a.created_at, a.is_deleted, a.organization_id, a.agent_type
            FROM blocks_agents ba JOIN agents a ON a.id = ba.agent_id
            WHERE ba.block_id = :bid
            """,
            bid=block_id,
        )
        live = [
            row
            for row in attached
            if not row.is_deleted and row.organization_id == org_id
        ]
        for row in live:
            for g in _q(
                """
                SELECT g.manager_agent_id, g.manager_type
                FROM groups_agents ga JOIN groups g ON g.id = ga.group_id
                WHERE ga.agent_id = :aid AND g.manager_type IN ('sleeptime', 'voice_sleeptime')
                  AND g.manager_agent_id IS NOT NULL
                """,
                aid=row.agent_id,
            ):
                manager_id = g.manager_agent_id
                manager = _q(
                    "SELECT id, is_deleted, organization_id, created_at FROM agents WHERE id = :mid",
                    mid=manager_id,
                )
                if manager and not manager[0].is_deleted and manager[0].organization_id == org_id:
                    owner = manager_id
                    break
            if owner:
                break

        # rule 2: single attachment -> that agent
        if owner is None and len(live) == 1:
            owner = live[0].agent_id

        # a conversation's own copy of a block is attached to no agent
        if owner is None and not live:
            of_a_conversation = _q(
                """
                SELECT DISTINCT a.id
                FROM blocks_conversations bc
                JOIN conversations c ON c.id = bc.conversation_id
                JOIN agents a ON a.id = c.agent_id
                WHERE bc.block_id = :bid AND NOT a.is_deleted AND a.organization_id = :org
                """,
                bid=block_id,
                org=org_id,
            )
            if len(of_a_conversation) == 1:
                owner = of_a_conversation[0].id

        # rule 3: group-shared -> the group's manager
        if owner is None:
            shared = _q(
                """
                SELECT g.manager_agent_id
                FROM groups_blocks gb JOIN groups g ON g.id = gb.group_id
                WHERE gb.block_id = :bid AND g.manager_agent_id IS NOT NULL
                """,
                bid=block_id,
            )
            for g in shared:
                manager = _q(
                    "SELECT id, is_deleted, organization_id FROM agents WHERE id = :mid",
                    mid=g.manager_agent_id,
                )
                if manager and not manager[0].is_deleted and manager[0].organization_id == org_id:
                    owner = g.manager_agent_id
                    break

        # rule 4: the oldest agents.created_at, agent_id tiebreak
        if owner is None and live:
            # an agent without a date counts as the newest
            ordered = sorted(live, key=lambda r: (r.created_at is None, r.created_at, r.agent_id))
            owner = ordered[0].agent_id

        if owner is not None:
            # non-companion: a live agent that is NOT (a) the owner or
            # (b) a member of a sleeptime/voice_sleeptime group read
            # from groups_agents whose manager is the owner and whose
            # agent_type matches the group type (the guard's rule).
            non_companion = []
            for r in live:
                if r.agent_id == owner:
                    continue
                companion_rows = _q(
                    """
                    SELECT g.manager_type
                    FROM groups_agents ga JOIN groups g ON g.id = ga.group_id
                    WHERE ga.agent_id = :aid AND g.manager_agent_id = :owner
                      AND g.manager_type IN ('sleeptime', 'voice_sleeptime')
                    """,
                    aid=r.agent_id,
                    owner=owner,
                )
                is_companion = any(
                    (gr.manager_type == "sleeptime" and r.agent_type == "sleeptime_agent")
                    or (gr.manager_type == "voice_sleeptime" and r.agent_type == "voice_sleeptime_agent")
                    for gr in companion_rows
                )
                if not is_companion:
                    non_companion.append(r.agent_id)
            if len(non_companion) >= 1:
                multi.append((block_id, org_id, len(non_companion)))
            owned[block_id] = owner

    for block_id, owner in owned.items():
        session.execute(
            sa.text("UPDATE block SET owner_agent_id = :owner WHERE id = :bid"),
            {"owner": owner, "bid": block_id},
        )
    for block_id, org_id, count in multi:
        _emit_owner_backfill_events(session, block_id, org_id, count)

    session.commit()
    session.close()


def downgrade() -> None:
    op.drop_index("ix_block_owner_agent_id", table_name="block")
    op.drop_column("block", "owner_cleared_at")
    op.drop_column("block", "owner_agent_id")
