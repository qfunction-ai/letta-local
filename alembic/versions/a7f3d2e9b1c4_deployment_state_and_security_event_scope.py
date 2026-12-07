"""Deployment state, and security events beyond the agent scope (v0.16.44 schema groundwork)

Two changes, neither of which changes behaviour for today's callers:

deployment_state — a new key/value table for deployment-wide state (feature gates,
migration markers, one-time flags). One row per key; `value` is required text,
`updated_at` defaults to now().

security_events gains scope. Later releases record events with no agent (admin
actions, authentication failures) and events about the deployment itself, so:

- agent_id and organization_id become nullable (the organizations foreign key stays);
- new nullable identity columns: principal_id, idp_issuer, idp_subject;
- a new `scope` column, NOT NULL DEFAULT 'agent', constrained by CHECK to
  'agent' | 'organization' | 'deployment';
- a scope-consistency CHECK: scope='agent' requires agent_id, scope='organization'
  requires organization_id, scope='deployment' requires both to be NULL;
- every existing row gets scope='agent' (all existing events have an agent).

The API's organization listing must never return deployment-scope rows; the filter
is added in the same change, in code.

ER-1.4 dry-run note: this migration changes no row values except setting
scope='agent' on existing rows. No secret material is read or written.

Postgres only (named CHECK constraints, DEFAULT now()); on any other dialect it
does nothing. The downgrade refuses (RuntimeError) when any deployment-scope row
exists: agent_id would have to become NOT NULL again, and those rows could not be
represented.

Revision ID: a7f3d2e9b1c4
Revises: f1c3d5e7a9b2
Create Date: 2026-12-07
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "a7f3d2e9b1c4"
down_revision: Union[str, None] = "f1c3d5e7a9b2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.create_table(
        "deployment_state",
        sa.Column("key", sa.String(), nullable=False),
        sa.Column("value", sa.String(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("key"),
    )
    op.add_column("security_events", sa.Column("principal_id", sa.String(), nullable=True))
    op.add_column("security_events", sa.Column("idp_issuer", sa.String(), nullable=True))
    op.add_column("security_events", sa.Column("idp_subject", sa.String(), nullable=True))
    op.add_column(
        "security_events",
        sa.Column("scope", sa.String(), nullable=False, server_default="agent"),
    )
    # the server_default fills existing rows; the UPDATE is belt-and-braces for
    # rows written between the DDL and the constraint in a non-transactional run
    op.execute("UPDATE security_events SET scope = 'agent' WHERE scope IS NULL OR scope = ''")
    op.create_check_constraint(
        "ck_security_events_scope_value", "security_events", "scope IN ('agent', 'organization', 'deployment')"
    )
    op.create_check_constraint(
        "ck_security_events_scope_shape",
        "security_events",
        "(scope = 'agent' AND agent_id IS NOT NULL)"
        " OR (scope = 'organization' AND organization_id IS NOT NULL)"
        " OR (scope = 'deployment' AND agent_id IS NULL AND organization_id IS NULL)",
    )
    op.alter_column("security_events", "agent_id", nullable=True)
    op.alter_column("security_events", "organization_id", nullable=True)


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    has_deployment = op.get_bind().execute(
        sa.text("SELECT EXISTS (SELECT 1 FROM security_events WHERE scope = 'deployment')")
    )
    if has_deployment.scalar():
        raise RuntimeError(
            "downgrade refused: security_events holds deployment-scope rows; agent_id cannot become NOT NULL "
            "while they exist. Delete or re-scope those rows first."
        )
    op.execute("UPDATE security_events SET agent_id = '__deployment_scope__' WHERE agent_id IS NULL")
    op.execute("UPDATE security_events SET organization_id = '__deployment_scope__' WHERE organization_id IS NULL")
    op.alter_column("security_events", "agent_id", nullable=False)
    op.alter_column("security_events", "organization_id", nullable=False)
    op.execute("UPDATE security_events SET agent_id = NULL WHERE agent_id = '__deployment_scope__'")
    op.execute("UPDATE security_events SET organization_id = NULL WHERE organization_id = '__deployment_scope__'")
    op.drop_constraint("ck_security_events_scope_shape", "security_events", type_="check")
    op.drop_constraint("ck_security_events_scope_value", "security_events", type_="check")
    op.drop_column("security_events", "scope")
    op.drop_column("security_events", "idp_subject")
    op.drop_column("security_events", "idp_issuer")
    op.drop_column("security_events", "principal_id")
    op.drop_table("deployment_state")
