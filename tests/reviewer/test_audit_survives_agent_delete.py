"""Deleting an agent keeps its security audit trail.

security_events.agent_id and security_events.step_id were foreign keys with ON DELETE CASCADE, added to fix
agent-deletion errors. So deleting an agent (or its steps) deleted every denial, approval, canary and migration
record for it: a caller could erase the evidence by deleting the agent. The audit table is append-only by design
(SecurityEvent's docstring).

Migration f1c3d5e7a9b2 drops both foreign keys, and the ORM declares the columns without them. The events keep
the agent and step ids after the agent is gone, and the org-scoped list endpoint still returns them by agent_id.
`alembic check` (the Migration Tester) keeps the ORM and the migrations in step.
"""

import ast
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "alembic/versions/f1c3d5e7a9b2_security_events_survive_agent_delete.py"
ORM = ROOT / "letta/orm/security_event.py"


def _column_call(name):
    tree = ast.parse(ORM.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name:
            return ast.unparse(node.value)
    raise AssertionError(name)


def test_the_orm_declares_agent_and_step_without_a_foreign_key():
    assert "ForeignKey" not in _column_call("agent_id")
    assert "ForeignKey" not in _column_call("step_id")
    assert "index=True" in _column_call("agent_id")  # the agent filter stays indexed
    assert "ForeignKey('organizations.id')" in _column_call("organization_id").replace('"', "'")  # unchanged


def _migration():
    spec = importlib.util.spec_from_file_location("ds2_migration", MIGRATION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_migration_drops_both_foreign_keys():
    text = MIGRATION.read_text()
    assert 'down_revision: Union[str, None] = "e7d1a3b5c9f2"' in text
    assert "security_events_agent_id_fkey" in text and "security_events_step_id_fkey" in text
    up = text.split("def upgrade()", 1)[1].split("def downgrade()", 1)[0]
    assert up.count("DROP CONSTRAINT IF EXISTS") == 2
    assert 'if op.get_bind().dialect.name != "postgresql":' in up


def test_the_downgrade_does_not_fail_on_orphaned_events():
    # After the upgrade, events can outlive their agent; re-adding a validated FK would fail on them.
    down = MIGRATION.read_text().split("def downgrade()", 1)[1]
    assert down.count("NOT VALID") == 2 and "ON DELETE CASCADE" in down


def test_it_is_the_only_head():
    # f1c3d5e7a9b2 has exactly one child (the scope groundwork migration);
    # the chain stays linear — no branch, ever.
    children = [p.name for p in (ROOT / "alembic/versions").glob("*.py") if '"f1c3d5e7a9b2"' in p.read_text() and p != MIGRATION]
    assert children == ["a7f3d2e9b1c4_deployment_state_and_security_event_scope.py"], children
    ds1 = (ROOT / "alembic/versions/e7d1a3b5c9f2_clear_legacy_plaintext_secrets.py").read_text()
    assert "e7d1a3b5c9f2" in ds1


def test_the_list_endpoint_needs_no_agent_row():
    src = (ROOT / "letta/server/rest_api/routers/v1/security.py").read_text()
    body = src.split("async def list_security_events(", 1)[1].split("\n@router", 1)[0]
    # the visibility is set-based: an actor's organization (or, for an
    # app, its attached organizations) — never an agent join
    assert "organization_id.in_(org_scope)" in body
    assert "join(" not in body and "get_agent" not in body  # events of a deleted agent stay listable
