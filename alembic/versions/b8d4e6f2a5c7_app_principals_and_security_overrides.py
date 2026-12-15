"""Application principals, per-agent security overrides, and network grants (v0.16.44 groundwork part 2)

Schema for application identity and per-agent security provenance. Nothing
uses these tables at runtime yet; this round only creates them and carries
over the existing explicit opt-outs.

app_principals — an application principal that can hold credentials and
organizations. status is CHECK-constrained to 'active' | 'revoked'.

app_organizations — which organizations belong to which app. UNIQUE
(organization_id): an organization belongs to at most one app.

app_credentials — hashed application credentials. token_hash is a SHA-256
hex digest and UNIQUE; the plaintext token is never stored.

users gains external identity columns (external_issuer, external_subject),
nullable, with a CHECK that both are null or both are set, and a partial
UNIQUE index on (organization_id, external_issuer, external_subject) where
both are not null.

agent_security_overrides — the provenance record of explicit per-agent
security opt-outs. The data migration carries existing explicit opt-outs
over as set by the admin ('admin'), because before v0.16.44 only password
holders could set them:
- agents.metadata.enable_content_validation explicitly false
  → kind 'content_validation_off';
- the stored tool-call policy's loop_detection.enabled explicitly false
  → kind 'loop_detection_off';
- agents.metadata.token_budget_run an integer above 500000
  → kind 'budget_increase', value {"token_budget_run": <n>}.
The source values are left unchanged (dry-run note: no row values change
except inserting the override rows; no secret material is read or
written). The migration logs counts per kind, never values.

tool_network_grants — a per-tool network grant, keyed by tool_id.

Postgres only (named constraints, JSONB, partial UNIQUE index); on any
other dialect it does nothing. The downgrade refuses when any
agent_security_overrides row exists — the carried-over opt-outs would be
lost — and otherwise drops everything created here.

Revision ID: b8d4e6f2a5c7
Revises: a7f3d2e9b1c4
Create Date: 2026-12-07
"""

import json
import logging
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "b8d4e6f2a5c7"
down_revision: Union[str, None] = "a7f3d2e9b1c4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

logger = logging.getLogger("alembic.runtime.migration")


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.create_table(
        "app_principals",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False, server_default="active"),
        sa.Column("identity_config", postgresql.JSONB(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("status IN ('active', 'revoked')", name="ck_app_principals_status"),
    )
    op.create_table(
        "app_organizations",
        sa.Column("app_id", sa.String(), sa.ForeignKey("app_principals.id", ondelete="CASCADE"), nullable=False),
        sa.Column("organization_id", sa.String(), sa.ForeignKey("organizations.id"), nullable=False),
        sa.Column("acknowledged_shared_default", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("app_id", "organization_id"),
        sa.UniqueConstraint("organization_id", name="uq_app_organizations_organization_id"),
    )
    op.create_table(
        "app_credentials",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("app_id", sa.String(), sa.ForeignKey("app_principals.id", ondelete="CASCADE"), nullable=False),
        sa.Column("token_hash", sa.String(), nullable=False),
        sa.Column("display_prefix", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("token_hash", name="uq_app_credentials_token_hash"),
    )
    op.add_column("users", sa.Column("external_issuer", sa.String(), nullable=True))
    op.add_column("users", sa.Column("external_subject", sa.String(), nullable=True))
    op.create_check_constraint(
        "ck_users_external_identity_pair",
        "users",
        "(external_issuer IS NULL AND external_subject IS NULL) OR (external_issuer IS NOT NULL AND external_subject IS NOT NULL)",
    )
    op.create_index(
        "uq_users_external_identity",
        "users",
        ["organization_id", "external_issuer", "external_subject"],
        unique=True,
        postgresql_where=sa.text("external_issuer IS NOT NULL AND external_subject IS NOT NULL"),
    )
    op.create_table(
        "agent_security_overrides",
        sa.Column("agent_id", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("value", postgresql.JSONB(), nullable=True),
        sa.Column("set_by", sa.String(), nullable=False),
        sa.Column("set_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("agent_id", "kind"),
        sa.CheckConstraint(
            "kind IN ('content_validation_off', 'loop_detection_off', 'budget_increase')",
            name="ck_agent_security_overrides_kind",
        ),
    )
    _carry_over_opt_outs(op)
    op.create_table(
        "tool_network_grants",
        sa.Column("tool_id", sa.String(), sa.ForeignKey("tools.id", ondelete="CASCADE"), nullable=False),
        sa.Column("grant_hash", sa.String(), nullable=False),
        sa.Column("granted_by", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("tool_id"),
    )


def _carry_over_opt_outs(op) -> None:
    """Carry existing explicit opt-outs into agent_security_overrides.

    Mirrors the runtime readers: agent metadata via
    BaseAgent's metadata dict (letta/security/agent_security.py init_security
    reads agent_state.metadata['enable_content_validation'] and
    ['token_budget_run']); the stored tool-call policy JSON via
    ToolCallPolicyModel.policy (letta/security/agent_security.py
    load_tool_call_policy hands it to ToolCallPolicy, whose loop_detection
    config has 'enabled' — letta/security/policy.py LoopDetectionConfig).
    Values are recorded as set by the admin: before v0.16.44 only password
    holders could set them. Source values are left unchanged; counts are
    logged per kind, never values.
    """
    bind = op.get_bind()
    counts = {"content_validation_off": 0, "loop_detection_off": 0, "budget_increase": 0}

    agents = bind.execute(
        sa.text("SELECT id, metadata_ FROM agents WHERE metadata_ IS NOT NULL")
    )
    for agent_id, metadata_json in agents:
        metadata = _as_dict(metadata_json)
        cv = metadata.get("enable_content_validation")
        if cv is False:
            _insert_override(bind, agent_id, "content_validation_off", None)
            counts["content_validation_off"] += 1
        budget = metadata.get("token_budget_run")
        if isinstance(budget, int) and not isinstance(budget, bool) and budget > 500000:
            _insert_override(bind, agent_id, "budget_increase", {"token_budget_run": budget})
            counts["budget_increase"] += 1

    policies = bind.execute(
        sa.text("SELECT agent_id, policy FROM tool_call_policies WHERE policy IS NOT NULL")
    )
    for agent_id, policy_json in policies:
        policy = _as_dict(policy_json)
        loop_config = policy.get("loop_detection")
        if isinstance(loop_config, dict) and loop_config.get("enabled") is False:
            _insert_override(bind, agent_id, "loop_detection_off", None)
            counts["loop_detection_off"] += 1

    for kind, count in sorted(counts.items()):
        logger.info(f"agent_security_overrides carry-over: {kind}: {count} agent(s)")


def _as_dict(raw):
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (str, bytes)):
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _insert_override(bind, agent_id, kind, value):
    statement = sa.text(
        "INSERT INTO agent_security_overrides (agent_id, kind, value, set_by) VALUES (:agent_id, :kind, :value, 'admin')"
    ).bindparams(sa.bindparam("value", type_=postgresql.JSONB))
    bind.execute(statement, {"agent_id": agent_id, "kind": kind, "value": value})


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    has_overrides = op.get_bind().execute(sa.text("SELECT EXISTS (SELECT 1 FROM agent_security_overrides)"))
    if has_overrides.scalar():
        raise RuntimeError(
            "downgrade refused: agent_security_overrides holds carried-over opt-outs; "
            "dropping the table would lose the provenance record. Clear the table first."
        )
    op.drop_table("tool_network_grants")
    op.drop_table("agent_security_overrides")
    op.drop_index("uq_users_external_identity", table_name="users")
    op.drop_constraint("ck_users_external_identity_pair", "users", type_="check")
    op.drop_column("users", "external_subject")
    op.drop_column("users", "external_issuer")
    op.drop_table("app_credentials")
    op.drop_table("app_organizations")
    op.drop_table("app_principals")
