"""Strip pre-.44 sandbox configs' network fields, with a restore record

Before v0.16.44 every sandbox config was made with the server password —
no creator column distinguishes admin-made from app-made. Network and
filesystem reach are admin-only now, so this fail-closed migration
strips the network fields (allow_tcp_connect, allow_tcp_bind) and the
three path grants (allowed_read/write/execute_paths) from EVERY stored
config, recording
what was removed (config id, org id, the removed fields and values,
the timestamp) in sandbox_config_upgrade_strips so an admin can restore
deliberately. An admin re-enables network for a tool with the admin
network-grant API; a config's allow_tcp_connect is re-set by an admin
PATCH.

collect_strips(bind) is the pure dry-run form: it returns the strips it
WOULD make (and per-org counts) without touching anything — upgrade()
calls it and applies.

Downgrade: restore every recorded removal from the strips table, then
drop the table.
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e5f6a7b8c9d0"
down_revision: Union[str, None] = "c71a9e4d5f20"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

STRIPPED_FIELDS = ("allow_tcp_connect", "allow_tcp_bind", "allowed_read_paths", "allowed_write_paths", "allowed_execute_paths")

logger = logging.getLogger("alembic.runtime.migration")


def collect_strips(bind) -> List[Dict]:
    """The dry-run form: what upgrade() WOULD strip. Pure — no writes."""
    strips = []
    rows = bind.execute(sa.text("SELECT id, organization_id, config FROM sandbox_configs"))
    for config_id, org_id, config_json in rows:
        if config_json is None:
            continue
        config = json.loads(config_json) if isinstance(config_json, str) else dict(config_json)
        inner = config.get("config") if isinstance(config.get("config"), dict) else config
        removed = {k: inner[k] for k in STRIPPED_FIELDS if k in inner}
        if removed:
            strips.append({"sandbox_config_id": config_id, "organization_id": org_id, "removed": removed})
    return strips


def upgrade(bind=None) -> None:
    if bind is None:
        bind = op.get_bind()
    op.create_table(
        "sandbox_config_upgrade_strips",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("sandbox_config_id", sa.String(), nullable=False),
        sa.Column("organization_id", sa.String(), nullable=True),
        sa.Column("removed", sa.JSON(), nullable=False),
        sa.Column("stripped_at", sa.DateTime(timezone=True), nullable=False),
    )
    strips = collect_strips(bind)
    per_org: Dict[str, int] = {}
    for strip in strips:
        config = bind.execute(
            sa.text("SELECT config FROM sandbox_configs WHERE id = :id"), {"id": strip["sandbox_config_id"]}
        ).scalar()
        parsed = json.loads(config) if isinstance(config, str) else dict(config)
        inner = parsed.get("config") if isinstance(parsed.get("config"), dict) else parsed
        for key in strip["removed"]:
            inner.pop(key, None)
        bind.execute(
            sa.text("UPDATE sandbox_configs SET config = :config WHERE id = :id"),
            {"config": json.dumps(parsed), "id": strip["sandbox_config_id"]},
        )
        bind.execute(
            sa.text(
                "INSERT INTO sandbox_config_upgrade_strips (id, sandbox_config_id, organization_id, removed, stripped_at) "
                "VALUES (:id, :cid, :oid, :removed, :at)"
            ),
            {
                "id": f"strip-{uuid.uuid4()}",
                "cid": strip["sandbox_config_id"],
                "oid": strip["organization_id"],
                "removed": json.dumps(strip["removed"]),
                "at": datetime.now(timezone.utc),
            },
        )
        per_org[strip["organization_id"] or "none"] = per_org.get(strip["organization_id"] or "none", 0) + 1
    logger.info(f"sandbox config network strip: {len(strips)} config(s) stripped — per organization: {per_org}")
    if not strips:
        logger.info("sandbox config network strip: nothing to strip")


def downgrade(bind=None) -> None:
    if bind is None:
        bind = op.get_bind()
    rows = bind.execute(sa.text("SELECT sandbox_config_id, removed FROM sandbox_config_upgrade_strips")).fetchall()
    for config_id, removed_json in rows:
        removed = json.loads(removed_json) if isinstance(removed_json, str) else dict(removed_json)
        config = bind.execute(sa.text("SELECT config FROM sandbox_configs WHERE id = :id"), {"id": config_id}).scalar()
        if config is None:
            continue
        parsed = json.loads(config) if isinstance(config, str) else dict(config)
        inner = parsed.get("config") if isinstance(parsed.get("config"), dict) else parsed
        for key, value in removed.items():
            inner[key] = value
        bind.execute(
            sa.text("UPDATE sandbox_configs SET config = :config WHERE id = :id"),
            {"config": json.dumps(parsed), "id": config_id},
        )
    logger.info(f"sandbox config network strip restore: {len(rows)} config(s) restored")
    op.drop_table("sandbox_config_upgrade_strips")
