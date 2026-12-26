"""The organization-attribution walk.

Fails for any table without `organization_id` unless the table is on
the reviewed allowlist of deployment-wide tables — AND fails when an
allowlisted table GAINS `organization_id`, because that entry is then
stale (the table joined the attributed world and the reason no longer
applies).
"""

import os


from letta.orm.base import Base

# the reviewed allowlist: deployment-wide tables and pure join tables —
# one reason per entry
ALLOWLIST = {
    "app_principals": "the tenant root; apps are themselves the tenants",
    "app_credentials": "an app's credentials; the app is the tenant",
    "organizations": "the tenant root itself",
    "deployment_state": "deployment-wide state by definition",
    "prompts": "unused legacy table — only the ORM registration references it in letta/",
    "file_contents": "content keyed by file_id; the file row carries the org",
    "agent_security_overrides": "keyed by agent_id; the agent row carries the org",
    "tool_network_grants": "the admin-managed deployment-wide grant list (the sandbox-network design)",
    "agents_tags": "pure join table; both parents carry their own organization",
    "archives_agents": "pure join table; both parents carry their own organization",
    "blocks_agents": "pure join table; both parents carry their own organization",
    "blocks_conversations": "pure join table; both parents carry their own organization",
    "groups_agents": "pure join table; both parents carry their own organization",
    "groups_blocks": "pure join table; both parents carry their own organization",
    "identities_agents": "pure join table; both parents carry their own organization",
    "identities_blocks": "pure join table; both parents carry their own organization",
    "sources_agents": "pure join table; both parents carry their own organization",
    "tools_agents": "pure join table; both parents carry their own organization",
    "provider_trace_retention_lock": "the retention's deployment-wide lock row (one row for the whole deployment)",
    "security_event_retention_state": "one row for the whole deployment: up to which date old security events were deleted",
}


def test_every_table_carries_the_organization_or_is_allowlisted():
    """No org-less table outside the allowlist; no allowlist entry whose
    table has since gained the column (a stale entry)."""
    os.environ.setdefault("LETTA_PG_URI", "")
    tables = Base.metadata.tables
    assert len(tables) > 40, "the ORM metadata walk found almost no tables — the models did not load"

    without = sorted(name for name, table in tables.items() if "organization_id" not in {c.name for c in table.columns})
    stale = sorted(name for name, table in tables.items() if name in ALLOWLIST and "organization_id" in {c.name for c in table.columns})

    unlisted = [name for name in without if name not in ALLOWLIST]
    assert not unlisted, (
        "tables without organization_id and not on the reviewed allowlist "
        f"(each needs a one-line reason or an organization_id column): {unlisted}"
    )
    assert not stale, (
        "allowlist entries whose table HAS gained organization_id — the "
        f"entries are stale and should be removed: {stale}"
    )
