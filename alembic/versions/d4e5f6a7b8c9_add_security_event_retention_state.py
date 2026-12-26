"""Add the table that remembers up to which date old security events were deleted

One row. The index on security_events.created_at is there already (c7a1f3d2e890).

Revision ID: d4e5f6a7b8c9
Revises: c9e0f1a2b3d
Create Date: 2026-12-26 08:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "d4e5f6a7b8c9"
down_revision: Union[str, None] = "c9e0f1a2b3d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "security_event_retention_state",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("deleted_before", sa.DateTime(timezone=True), nullable=False),
        # the columns that every table has (letta/orm/base.py)
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True),
        sa.Column("is_deleted", sa.Boolean(), server_default=sa.text("FALSE"), nullable=False),
        sa.Column("_created_by_id", sa.String(), nullable=True),
        sa.Column("_last_updated_by_id", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("security_event_retention_state")
