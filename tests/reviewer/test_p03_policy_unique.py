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
    # One head, with P0-3 on its chain (later migrations, e.g. K-9 c41f9e2a7b3d, build on it).
    assert len(heads) == 1, heads
    parent = {}
    for name in revs.values():
        t = (VERSIONS / name).read_text()
        r = re.search(r"^revision(?::[^=]*)?\s*=\s*['\"]([^'\"]+)", t, re.M).group(1)
        d = re.search(r"^down_revision(?::[^=]*)?\s*=\s*['\"]([0-9a-f]+)['\"]", t, re.M)
        parent[r] = d.group(1) if d else None
    chain, node = [], heads[0]
    while node and node not in chain:
        chain.append(node)
        node = parent.get(node)
    assert "1877043c8c52" in chain, chain
    assert re.search(r"^down_revision[^=]*=\s*['\"]b8c9d0e1f2a3['\"]", MIGRATION.read_text(), re.M)


def _steps(sql):
    """The DO block's statements, in order, whitespace-normalised."""
    body = re.search(r"DO \$\$\s*BEGIN(.*)END\s*\$\$", sql, re.S)
    assert body, sql
    return [" ".join(st.split()) for st in body.group(1).split(";") if st.strip()]


def test_the_whole_change_is_one_do_block(monkeypatch):
    # At e064cc4a a bare LOCK TABLE failed at startup ("can only be used in transaction blocks"): two upstream
    # migrations leave alembic's connection in AUTOCOMMIT for the rest of a fresh install's run. One DO block
    # is one statement, so it is atomic and its LOCK is inside a transaction in either mode.
    for dup in ((0, 0), (3, 2)):
        mod, calls, bind = _load(monkeypatch, duplicates=dup)
        mod.upgrade()
        assert calls == [("execute", mod.DEDUP_SQL)], calls
        assert bind.queries == [mod.COUNT_SQL]  # read-only, for the log line


def test_the_block_locks_archives_deletes_then_constrains(monkeypatch):
    mod, _, _ = _load(monkeypatch)
    steps = _steps(mod.DEDUP_SQL)
    assert len(steps) == 4, steps
    assert steps[0] == "LOCK TABLE tool_call_policies IN SHARE ROW EXCLUSIVE MODE"
    assert steps[1].startswith("INSERT INTO security_events")
    assert steps[2].startswith("DELETE FROM tool_call_policies")
    assert steps[3] == "ALTER TABLE tool_call_policies ADD CONSTRAINT uq_tool_call_policies_agent_id UNIQUE (agent_id)"
    assert steps[1] == " ".join(mod.ARCHIVE_SQL.split()) and steps[2] == " ".join(mod.DELETE_SQL.split())


def test_no_colon_names_in_the_block(monkeypatch):
    # op.execute wraps the string in text(), where ":name" would become a bind parameter
    mod, _, _ = _load(monkeypatch)
    assert not re.search(r"(?:^|[^:\w]):\w", mod.DEDUP_SQL)


def test_why_autocommit_upstream_migrations_still_switch_the_connection():
    # if these ever stop doing it, the DO block is still correct; this records why it is needed
    for name in ("45402909a46b_add_concurrent_indexes_for_messages_.py", "a08c972e781b_add_index_on_agents_organization_id_and_.py"):
        text = (VERSIONS / name).read_text()
        assert 'connection.execution_options(isolation_level="AUTOCOMMIT")' in text, name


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
