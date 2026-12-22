"""The per-user conversation's mapping table (v0.16.45)

One new table: `conversation_user_scope`. It names which delegated end
user a conversation is the default conversation for, on which agent, in
which organization.

The surface gives each (agent, end user) pair its own conversation,
created on first use and stable after that. This table is the marker,
and its partial unique index makes "one default per (organization,
agent, user)" a database invariant rather than an application
convention: two concurrent first requests race on the index and the
loser rolls back.

- `is_default` is on the table because the index needs it. A fork
  carries `is_default = false`, never matches the index, and so can
  never become the per-user conversation.
- The partial index is declared with BOTH `postgresql_where` and
  `sqlite_where`. With only the Postgres one, SQLite would build a FULL
  unique index on (organization_id, agent_id, user_id) - and that would
  refuse a fork, which is the one thing the table has to allow.
- The foreign keys cascade: deleting the conversation deletes the
  mapping row, and deleting the agent deletes it too.

Both dialects: the table is plain enough that there is nothing
Postgres-only about it. The downgrade drops the table.

Revision ID: c9e0f1a2b3d
Revises: c8d9e0f1a2b3
Create Date: 2026-12-21
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "c9e0f1a2b3d"
down_revision: Union[str, None] = "c8d9e0f1a2b3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "conversation_user_scope",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("conversation_id", sa.String(), nullable=False),
        sa.Column("agent_id", sa.String(), nullable=False),
        sa.Column("organization_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("is_default", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        # the base mixin's columns (created_at, updated_at, is_deleted,
        # created_by_id, last_updated_by_id) - is_deleted is the soft
        # delete's flag
        sa.Column("is_deleted", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        # the base mixin's columns are NULLABLE: the mixin declares
        # them as Optional[datetime] with a server default, and the
        # alembic drift check compares the model's nullability with
        # the table's
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True),
        sa.Column("_created_by_id", sa.String(), nullable=True),
        sa.Column("_last_updated_by_id", sa.String(), nullable=True),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "uq_conversation_user_scope_default",
        "conversation_user_scope",
        ["organization_id", "agent_id", "user_id"],
        unique=True,
        postgresql_where=sa.text("is_default"),
        sqlite_where=sa.text("is_default"),
    )


def downgrade() -> None:
    op.drop_index("uq_conversation_user_scope_default", table_name="conversation_user_scope")
    op.drop_table("conversation_user_scope")
