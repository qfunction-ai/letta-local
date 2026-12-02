"""BYOK model handles use the provider's own name (v0.16.42 K-9)

Until v0.16.42, a BYOK OpenAI provider with a custom base URL named its models
"openai-proxy/<model>", the same handles the server's own provider uses (and
"baseten/...", or a vLLM/SGLang/OpenAI-compatible handle_base, likewise). A
handle lookup preferred the org's own model, so while such a BYOK provider
existed, every agent in the org on the shared handle ran against the BYOK
provider's endpoint, from its next run on. The code now names BYOK handles
"<provider name>/<model>" and resolves a shared handle to the server's model.
This migration brings stored rows in line.

For every BYOK model whose handle does not start with "<its provider's name>/"
(provider names may themselves contain "/"):

1. Agents (llm_config, same org, same handle, provider_name = that BYOK
   provider) are decided one by one:
   - Re-pointed to "<provider>/<model>" (they keep using the BYOK provider)
     when the agent has a recorded creator and it is the provider's creator,
     or when no server model has the old handle (the agent can only have
     meant the BYOK model). A re-pointed agent's compaction model and its
     conversations' model overrides move with it when they named the old handle.
   - Otherwise left on the old handle, which now resolves to the server's
     model again.
   Each decision is recorded in security_events as a model_route_migrated
   event ("pinned_to_byok" or "returned_to_server"), with both handles.
2. The model row is renamed to "<provider>/<model>". If that handle already
   exists for the org (a later sync made it), the old row is soft-deleted.

A BYOK provider whose own name is a server handle prefix (created before
v0.16.42 refused such names) keeps its rows, but its agents on a handle the
server also has now resolve to the server's model. Each such agent is recorded
as a model_route_migrated event ("shadowed_by_server"); the release notes tell
operators to re-create such providers under another name.

Agents' embedding configs are not touched: BYOK embedding handles already used
the provider's name. llm_batch_items (in-flight batch state) is not touched.

One statement (a DO block), so it is atomic whether or not the connection is in
AUTOCOMMIT (see 1877043c8c52). Postgres only; on any other dialect it does
nothing. The downgrade does nothing, and is not a way back: on an older version,
the renamed rows don't match the handles that version expects. Restore the
pre-upgrade backup to go back.

Revision ID: c41f9e2a7b3d
Revises: 1877043c8c52
Create Date: 2026-12-01 13:00:00.000000

"""
import logging
from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c41f9e2a7b3d"
down_revision: Union[str, None] = "1877043c8c52"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# BYOK model rows whose handle prefix is not the provider's own name, with the handle they get.
MAP_SQL = """
CREATE TEMP TABLE k9_map ON COMMIT DROP AS
SELECT pm.id AS model_id, pm.organization_id AS org_id, pm.model_type,
       pm.handle AS old_handle,
       p.name || '/' || substr(pm.handle, strpos(pm.handle, '/') + 1) AS new_handle,
       p.name AS provider_name, p._created_by_id AS provider_owner
FROM provider_models pm
JOIN providers p ON p.id = pm.provider_id
WHERE p.provider_category = 'byok'
  AND p.is_deleted = FALSE AND pm.is_deleted = FALSE
  AND strpos(pm.handle, '/') > 0
  AND NOT starts_with(pm.handle, p.name || '/')
"""

# Each affected agent, and whether it stays on the BYOK provider.
DECIDE_SQL = """
CREATE TEMP TABLE k9_agents ON COMMIT DROP AS
SELECT a.id AS agent_id, a.organization_id AS org_id, m.old_handle, m.new_handle, m.provider_name,
       ((a._created_by_id IS NOT NULL AND a._created_by_id = m.provider_owner)
        OR NOT EXISTS (SELECT 1 FROM provider_models g
                       WHERE g.organization_id IS NULL AND g.is_deleted = FALSE
                         AND g.handle = m.old_handle AND g.model_type = 'llm')) AS pin
FROM agents a
JOIN k9_map m ON m.model_type = 'llm'
             AND a.organization_id = m.org_id
             AND a.llm_config IS NOT NULL
             AND a.llm_config->>'handle' = m.old_handle
             AND a.llm_config->>'provider_name' = m.provider_name
WHERE a.is_deleted = FALSE
"""

AUDIT_SQL = """
INSERT INTO security_events (id, agent_id, organization_id, event_type, event_data, actor_id,
                             created_at, updated_at, is_deleted)
SELECT 'sevt-k9-' || k.agent_id, k.agent_id, k.org_id, 'model_route_migrated',
       json_build_object('method', CASE WHEN k.pin THEN 'pinned_to_byok' ELSE 'returned_to_server' END,
                         'migration', 'c41f9e2a7b3d',
                         'byok_provider', k.provider_name,
                         'old_handle', k.old_handle,
                         'new_handle', CASE WHEN k.pin THEN k.new_handle ELSE k.old_handle END),
       NULL, now(), now(), FALSE
FROM k9_agents k
"""

PIN_SQL = """
UPDATE agents a
SET llm_config = jsonb_set(a.llm_config::jsonb, '{handle}', to_jsonb(k.new_handle))::json
FROM k9_agents k
WHERE a.id = k.agent_id AND k.pin
"""

# A pinned agent's compaction model and its conversations' model overrides follow it when they named
# the old handle (at creation the compaction model defaults to the agent's own handle).
COMPACTION_SQL = """
UPDATE agents a
SET compaction_settings = jsonb_set(a.compaction_settings::jsonb, '{model}', to_jsonb(k.new_handle))::json
FROM k9_agents k
WHERE a.id = k.agent_id AND k.pin
  AND a.compaction_settings IS NOT NULL
  AND a.compaction_settings::jsonb->>'model' = k.old_handle
"""

CONVERSATIONS_SQL = """
UPDATE conversations c
SET model = k.new_handle
FROM k9_agents k
WHERE c.agent_id = k.agent_id AND k.pin AND c.model = k.old_handle
"""

# BYOK providers whose own name is a server handle prefix: their agents on a handle the server also has
# now resolve to the server's model. Recorded, not changed.
SHADOWED_SQL = """
INSERT INTO security_events (id, agent_id, organization_id, event_type, event_data, actor_id,
                             created_at, updated_at, is_deleted)
SELECT 'sevt-k9s-' || a.id, a.id, a.organization_id, 'model_route_migrated',
       json_build_object('method', 'shadowed_by_server', 'migration', 'c41f9e2a7b3d',
                         'byok_provider', p.name, 'old_handle', a.llm_config->>'handle',
                         'new_handle', a.llm_config->>'handle'),
       NULL, now(), now(), FALSE
FROM agents a
JOIN providers p ON p.organization_id = a.organization_id
                AND p.provider_category = 'byok' AND p.is_deleted = FALSE
                AND p.name = a.llm_config->>'provider_name'
WHERE a.is_deleted = FALSE AND a.llm_config IS NOT NULL
  AND starts_with(a.llm_config->>'handle', p.name || '/')
  AND EXISTS (SELECT 1 FROM provider_models g
              WHERE g.organization_id IS NULL AND g.is_deleted = FALSE AND g.model_type = 'llm'
                AND g.handle = a.llm_config->>'handle')
  AND NOT EXISTS (SELECT 1 FROM security_events e WHERE e.id = 'sevt-k9s-' || a.id)
"""

RETIRE_SQL = """
UPDATE provider_models pm
SET is_deleted = TRUE
FROM k9_map m
WHERE pm.id = m.model_id
  AND EXISTS (SELECT 1 FROM provider_models o
              WHERE o.id <> pm.id AND o.is_deleted = FALSE
                AND o.organization_id IS NOT DISTINCT FROM m.org_id
                AND o.model_type = m.model_type AND o.handle = m.new_handle)
"""

RENAME_SQL = """
UPDATE provider_models pm
SET handle = m.new_handle
FROM k9_map m
WHERE pm.id = m.model_id AND pm.is_deleted = FALSE
"""

COUNT_SQL = MAP_SQL.replace("CREATE TEMP TABLE k9_map ON COMMIT DROP AS", "SELECT count(*) FROM (") + ") s"

# One statement: atomic whether or not the connection is in AUTOCOMMIT (see 1877043c8c52).
MIGRATE_SQL = f"""
DO $$
BEGIN
    {MAP_SQL.strip()};
    {DECIDE_SQL.strip()};
    {AUDIT_SQL.strip()};
    {PIN_SQL.strip()};
    {COMPACTION_SQL.strip()};
    {CONVERSATIONS_SQL.strip()};
    {SHADOWED_SQL.strip()};
    {RETIRE_SQL.strip()};
    {RENAME_SQL.strip()};
END
$$
"""

log = logging.getLogger("alembic.runtime.migration")


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    rows = bind.execute(sa.text(COUNT_SQL)).scalar()
    if rows:
        log.warning(
            "K-9: %d BYOK model handle(s) used a prefix that is not the provider's name: renaming them to "
            "'<provider>/<model>'; affected agents are recorded in security_events (model_route_migrated)",
            rows,
        )
    op.execute(MIGRATE_SQL)


def downgrade() -> None:
    pass
