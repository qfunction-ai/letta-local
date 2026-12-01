"""v0.16.42 P0-3: one tool call policy per agent, and the models match the migrations (reviewer-authored).

The ORM declared tool_call_policies.agent_id unique, but no migration created the constraint. Two concurrent
first saves could insert two rows; every read then raised (scalar_one_or_none), so the agent failed closed to
deny-all and its policy could not be read, saved or deleted. Migration 1877043c8c52 locks the table, keeps the
latest row per agent, records each removed row in security_events, and adds uq_tool_call_policies_agent_id.
_save_policy retries once when its insert loses the race.

`alembic check` also reported drift on blocks_tags and provider_trace_metadata (upstream tables): the models
now declare what the migrations created, so no database change is needed for them.

The migration is loaded with stand-in `alembic` and `sqlalchemy` modules that record the operations, so these
tests run without a database; the SQL itself was run on Postgres 16 by the reviewer (Interim-209).
"""

import ast
import importlib.util
import pathlib
import re
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[2]
VERSIONS = ROOT / "alembic/versions"
MIGRATION = VERSIONS / "1877043c8c52_tool_call_policies_unique_agent.py"
ORM = ROOT / "letta/orm"
ROUTER = ROOT / "letta/server/rest_api/routers/v1/agent_policies.py"


# ------------------------------------------------------------------ the migration, run against a recorder


class _Bind:
    def __init__(self, dialect, duplicates):
        self.dialect = types.SimpleNamespace(name=dialect)
        self._duplicates = duplicates
        self.queries = []

    def execute(self, sql):
        self.queries.append(sql)
        return types.SimpleNamespace(one=lambda: self._duplicates)


def _load(monkeypatch, dialect="postgresql", duplicates=(0, 0)):
    calls = []
    bind = _Bind(dialect, duplicates)
    op = types.SimpleNamespace(
        get_bind=lambda: bind,
        execute=lambda sql: calls.append(("execute", sql)),
        create_unique_constraint=lambda *a, **k: calls.append(("create_unique_constraint", a, k)),
        drop_constraint=lambda *a, **k: calls.append(("drop_constraint", a, k)),
    )
    alembic = types.ModuleType("alembic")
    alembic.op = op
    sa = types.ModuleType("sqlalchemy")
    sa.text = lambda s: s
    monkeypatch.setitem(sys.modules, "alembic", alembic)
    monkeypatch.setitem(sys.modules, "sqlalchemy", sa)
    spec = importlib.util.spec_from_file_location("p03_migration", MIGRATION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, calls, bind


def test_migration_is_the_single_head_after_b8c9d0e1f2a3():
    revs, downs = {}, set()
    for f in VERSIONS.glob("*.py"):
        t = f.read_text()
        rev = re.search(r"^revision(?::[^=]*)?\s*=\s*['\"]([^'\"]+)", t, re.M)
        down = re.search(r"^down_revision(?::[^=]*)?\s*=\s*(.+)$", t, re.M)
        if rev:
            revs[rev.group(1)] = f.name
            downs.update(re.findall(r"['\"]([0-9a-f]+)['\"]", down.group(1)))
    heads = sorted(r for r in revs if r not in downs)
    assert heads == ["1877043c8c52"], heads
    assert re.search(r"^down_revision[^=]*=\s*['\"]b8c9d0e1f2a3['\"]", MIGRATION.read_text(), re.M)


def test_no_duplicates_locks_then_adds_the_named_constraint(monkeypatch):
    mod, calls, _ = _load(monkeypatch)
    mod.upgrade()
    assert calls[0] == ("execute", mod.LOCK_SQL)
    assert "LOCK TABLE tool_call_policies IN SHARE ROW EXCLUSIVE MODE" in mod.LOCK_SQL
    assert calls[-1] == ("create_unique_constraint", ("uq_tool_call_policies_agent_id", "tool_call_policies", ["agent_id"]), {})
    assert len(calls) == 2, calls  # nothing archived or deleted


def test_duplicates_are_archived_before_they_are_deleted(monkeypatch):
    mod, calls, bind = _load(monkeypatch, duplicates=(3, 2))
    mod.upgrade()
    assert [c[0] for c in calls] == ["execute", "execute", "execute", "create_unique_constraint"]
    assert calls[1] == ("execute", mod.ARCHIVE_SQL)
    assert calls[2] == ("execute", mod.DELETE_SQL)
    assert bind.queries == [mod.COUNT_SQL]  # counted after the lock (the lock is calls[0])


def test_not_postgres_does_nothing(monkeypatch):
    mod, calls, _ = _load(monkeypatch, dialect="sqlite", duplicates=(3, 2))
    mod.upgrade()
    mod.downgrade()
    assert calls == []


def test_downgrade_drops_the_constraint(monkeypatch):
    mod, calls, _ = _load(monkeypatch)
    mod.downgrade()
    assert calls == [("drop_constraint", ("uq_tool_call_policies_agent_id", "tool_call_policies"), {"type_": "unique"})]


def test_the_kept_row_is_the_latest_write(monkeypatch):
    mod, _, _ = _load(monkeypatch)
    order = re.search(r"ORDER BY (.+?)\)\s*$", mod.COUNT_SQL, re.S | re.M).group(1)
    assert " ".join(order.split()) == (
        "COALESCE(updated_at, created_at) DESC NULLS LAST, created_at DESC NULLS LAST, id DESC"
    )
    for sql in (mod.COUNT_SQL, mod.ARCHIVE_SQL, mod.DELETE_SQL):
        assert "PARTITION BY agent_id" in sql and "rn > 1" in sql


def test_the_audit_event_keeps_policy_meaning_the_policy_in_force(monkeypatch):
    # every policy_updated event's "policy" is the state after the event; the removed one is kept beside it
    mod, _, _ = _load(monkeypatch)
    sql = " ".join(mod.ARCHIVE_SQL.split())
    assert "INSERT INTO security_events" in sql and "'policy_updated'" in sql
    assert "'method', 'migration_dedup'" in sql
    assert "'policy', r.kept_policy" in sql
    assert "'removed_policy', r.policy" in sql
    assert "'sevt-p03-' || r.id" in sql


# ------------------------------------------------------------------ the models declare what the migrations made


def _table_args(path, cls):
    tree = ast.parse(path.read_text())
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    for node in klass.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__table_args__" for t in node.targets):
            return ast.unparse(node.value), klass
    return None, klass


def test_tool_call_policy_model_declares_the_constraint_and_the_index():
    args, klass = _table_args(ORM / "tool_call_policy.py", "ToolCallPolicyModel")
    assert args is not None
    assert "UniqueConstraint('agent_id', name='uq_tool_call_policies_agent_id')" in args
    assert "Index('ix_tool_call_policies_organization_id', 'organization_id')" in args
    # one named constraint, not also an unnamed unique=True on the column
    assert "unique=True" not in ast.unparse(klass)


def test_blocks_tags_model_has_only_its_primary_key():
    args, _ = _table_args(ORM / "blocks_tags.py", "BlocksTags")
    assert args is None, args


def test_provider_trace_metadata_model_uses_the_unique_index():
    args, _ = _table_args(ORM / "provider_trace_metadata.py", "ProviderTraceMetadata")
    assert "Index('ix_provider_trace_metadata_id', 'id', unique=True)" in args
    assert "uq_provider_trace_metadata_id" not in args
    assert "Index('ix_provider_trace_metadata_step_id', 'step_id')" in args


# ------------------------------------------------------------------ the save path


def test_save_policy_retries_once_when_its_insert_loses_the_race():
    tree = ast.parse(ROUTER.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_save_policy")
    tries = [n for n in ast.walk(fn) if isinstance(n, ast.Try)]
    assert len(tries) == 1
    t = tries[0]
    assert [ast.unparse(h.type) for h in t.handlers] == ["IntegrityError"]
    assert ast.unparse(t.body[0]).strip() == "await _create_or_update()"
    assert ast.unparse(t.handlers[0].body[0]).strip() == "await _create_or_update()"
    assert len(t.handlers[0].body) == 1  # once, not a loop
    inner = next(n for n in ast.walk(fn) if isinstance(n, ast.AsyncFunctionDef) and n.name == "_create_or_update")
    src = ast.unparse(inner)
    assert "scalar_one_or_none()" in src and "session.add(policy_model)" in src and "policy_model.policy = policy_dict" in src
