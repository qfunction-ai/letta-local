"""add principal_scope to security_events

The principal that caused the event carries its own scope — 'deployment'
for the admin principal, 'app' for an application principal, NULL for
events not caused by an API call. This is SEPARATE from security_events.
scope: that column records what the event is ABOUT (an agent, an
organization, the deployment), and its shape constraints mean an admin
action on an agent could not carry the principal's scope there.

Revision ID: b7c8d9e0f1a2
Revises: e5f6a7b8c9d0
Create Date: 2026-12-10
"""

from typing import Union

import sqlalchemy as sa
from alembic import op

revision: str = "b7c8d9e0f1a2"
down_revision: Union[str, None] = "e5f6a7b8c9d0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "security_events",
        sa.Column(
            "principal_scope",
            sa.String(),
            nullable=True,
            doc="The scope of the principal that caused this event: 'deployment' (admin), 'app', or NULL when the event was not caused by an API call.",
        ),
    )


def downgrade() -> None:
    op.drop_column("security_events", "principal_scope")
