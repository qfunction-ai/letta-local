"""Deployment-state and security-event scope: the schema groundwork for
events with no agent.

The security_events table gains a `scope` column ('agent' |
'organization' | 'deployment', CHECK-constrained together with the id
columns: agent-scope needs an agent, organization-scope needs an
organization, deployment-scope needs neither), nullable agent_id and
organization_id, and the three identity columns (principal_id,
idp_issuer, idp_subject). A new deployment_state table holds
deployment-wide key/value state with a race-safe set_if_absent.

The database-backed tests run on SQLite with the real ORM metadata
(the scope CHECKs are declared in Python, so SQLite enforces them too);
the migration itself is tested with SQL on Postgres through the same
seeded-schema path the Migration Tester uses (LETTA_TEST_PG_URI).
"""

import asyncio
import os
import pathlib
import unittest.mock
import uuid
from urllib.parse import urlparse

import pytest

from letta.security.audit import Attribution
from sqlalchemy import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "alembic/versions/a7f3d2e9b1c4_deployment_state_and_security_event_scope.py"


class _FakeRegistry:
    """Stands in for letta.server.db.db_registry with a test engine.

    Like the real registry's async_session, the context commits on a
    clean exit, so writes are visible to the next session.
    """

    def __init__(self, engine):
        self._sm = async_sessionmaker(engine, expire_on_commit=False)

    @staticmethod
    def async_session():
        import contextlib

        @contextlib.asynccontextmanager
        async def _ctx():
            async with _FakeRegistry._current._sm() as session:
                yield session
                await session.commit()

        return _ctx()


_FakeRegistry._current = None


async def _make_engine():
    """An in-memory SQLite engine with the real ORM metadata.

    check_same_thread=False matches the other in-memory aiosqlite tests
    (endpoint_report, stored_secret_scan, e1_v1_apply): when the full
    suite has already imported letta.orm.sqlite_functions, its global
    connect listener calls create_function on the raw connection from
    this thread, and aiosqlite owns the connection in its worker thread.
    """
    from letta.orm.sqlalchemy_base import SqlalchemyBase

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(SqlalchemyBase.metadata.create_all)
    return engine


@pytest.fixture()
def db_engine():
    """An in-memory SQLite engine with the real ORM metadata."""
    engine = asyncio.run(_make_engine())
    yield engine
    asyncio.run(engine.dispose())


@pytest.fixture()
def registry(db_engine):
    fake = _FakeRegistry(db_engine)
    _FakeRegistry._current = fake
    with unittest.mock.patch("letta.server.db.db_registry", fake):
        yield db_engine
    _FakeRegistry._current = None


def _patched_registry():
    """The patch target used inside asyncio.run bodies."""
    import letta.server.db as server_db

    return server_db


# ---- deployment-scope events store with no agent and no organization ----


def test_a_deployment_scope_event_stores_without_agent_or_organization(registry):
    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry

    async def body():
        async with db_registry.async_session() as session:
            event = SecurityEvent(
                id="sevt-dep-1",
                agent_id=None,
                organization_id=None,
                event_type="deployment_event",
                event_data={},
                scope="deployment",
            )
            session.add(event)
            await session.flush()
            return event.id

    assert asyncio.run(body()) == "sevt-dep-1"


# ---- agent-scope without agent_id is refused by the CHECK ----


def test_an_agent_scope_event_without_agent_id_is_refused(registry):
    from letta.orm.security_event import SecurityEvent
    from letta.server.db import db_registry
    from sqlalchemy.exc import IntegrityError

    async def body():
        async with db_registry.async_session() as session:
            session.add(
                SecurityEvent(
                    id="sevt-bad-1",
                    agent_id=None,
                    organization_id="org-1",
                    event_type="tool_executed",
                    event_data={},
                    scope="agent",
                )
            )
            await session.flush()

    try:
        asyncio.run(body())
    except IntegrityError:
        return
    raise AssertionError("the agent-scope row without agent_id was stored")


# ---- the organization listing never returns deployment rows ----


def test_the_organization_listing_excludes_deployment_rows(registry):
    from letta.orm.security_event import SecurityEvent
    from sqlalchemy import select

    fake = _FakeRegistry(registry)

    async def seed():
        async with fake.async_session() as session:
            session.add_all(
                [
                    SecurityEvent(id="sevt-a", agent_id="agent-1", organization_id="org-1", event_type="tool_executed", scope="agent"),
                    SecurityEvent(id="sevt-d", agent_id=None, organization_id=None, event_type="deployment_event", scope="deployment"),
                ]
            )
            await session.flush()

    asyncio.run(seed())

    async def body():
        async with fake.async_session() as session:
            stmt = select(SecurityEvent).where(SecurityEvent.organization_id == "org-1").where(SecurityEvent.scope != "deployment")
            return [e.id for e in (await session.execute(stmt)).scalars().all()]

    assert asyncio.run(body()) == ["sevt-a"]

    # the filter must live in the router itself: every list query the API
    # runs carries the exclusion (an organization listing on a deployment
    # with deployment-scope rows must not return them)
    router = pathlib.Path(ROOT, "letta/server/rest_api/routers/v1/security.py").read_text()
    assert 'SecurityEvent.scope != "deployment"' in router, "the router's org listing lost the deployment-scope exclusion"
    list_body = router.split("async def list_security_events", 1)[1].split("async def get_security_event", 1)[0]
    assert list_body.count('scope != "deployment"') == 1
    where_lines = [line for line in list_body.splitlines() if ".where(" in line]
    assert any("scope" in line and "deployment" in line for line in where_lines), where_lines


# ---- deployment_state ----


def test_set_if_absent_returns_false_on_the_second_call_and_does_not_overwrite(registry):
    from letta.orm.deployment_state import DeploymentStateManager

    fake = _FakeRegistry(registry)

    async def body():
        with unittest.mock.patch("letta.server.db.db_registry", fake):
            mgr = DeploymentStateManager()
            first = await mgr.set_if_absent("gate", "on")
            stored = await mgr.get("gate")
            second = await mgr.set_if_absent("gate", "off")
            after = await mgr.get("gate")
            await mgr.set("gate", "force")
            forced = await mgr.get("gate")
            missing = await mgr.get("nope")
            return first, stored, second, after, forced, missing

    first, stored, second, after, forced, missing = asyncio.run(body())
    assert first is True
    assert stored == "on"
    assert second is False
    assert after == "on", "the second set_if_absent must not overwrite"
    assert forced == "force", "plain set overwrites"
    assert missing is None


# ---- the migration on Postgres (seeded-schema path) ----


SCHEMA_SQL = """
CREATE TABLE security_events (id text PRIMARY KEY, agent_id text NOT NULL, organization_id text NOT NULL,
                              step_id text, run_id text, event_type text NOT NULL, event_data json,
                              actor_id text,
                              created_at timestamptz DEFAULT now(), updated_at timestamptz DEFAULT now(),
                              is_deleted boolean DEFAULT false NOT NULL,
                              _created_by_id text, _last_updated_by_id text);
"""

SETUP_SQL = """
INSERT INTO security_events (id, agent_id, organization_id, event_type, event_data, actor_id)
VALUES
  ('sevt-1', 'agent-1', 'org-1', 'tool_executed', '{}', 'user-1'),
  ('sevt-2', 'agent-2', 'org-1', 'tool_denied', '{}', NULL);
"""


def _migration():
    import importlib.util

    spec = importlib.util.spec_from_file_location("scope_migration", MIGRATION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pg_conn():
    uri = os.environ.get("LETTA_TEST_PG_URI")
    if not uri:
        pytest.skip("LETTA_TEST_PG_URI not set (the Migration Tester job sets it)")
    import pg8000.native as pg8000

    u = urlparse(uri)
    return pg8000.Connection(
        user=u.username, password=u.password, host=u.hostname or "localhost", port=u.port or 5432,
        database=(u.path or "/postgres").lstrip("/"),
    )


def _run_script(conn, sql):
    for stmt in [s.strip() for s in sql.split(";\n") if s.strip()]:
        conn.run(stmt)


def _rows(conn, query):
    return [tuple(r) for r in conn.run(query)]


def _migration_sql(mod, direction):
    import ast

    tree = ast.parse(pathlib.Path(MIGRATION).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == direction:
            return ast.unparse(node)
    raise AssertionError(direction)


@pytest.fixture()
def pg():
    conn = _pg_conn()
    schema = f"scpt_{uuid.uuid4().hex[:12]}"
    conn.run(f"CREATE SCHEMA {schema}")
    conn.run(f"SET search_path TO {schema}")
    conn.schema_name = schema
    try:
        yield conn
    finally:
        conn.run("SET search_path TO public")
        conn.run(f"DROP SCHEMA {schema} CASCADE")
        conn.close()


def test_upgrade_downgrade_on_a_seeded_database(pg):
    mod = _migration()
    _run_script(pg, SCHEMA_SQL)
    _run_script(pg, SETUP_SQL)

    # run the migration's upgrade via a tiny op shim on the live connection
    namespace = {"op": _OpShim(pg), "sa": __import__("sqlalchemy"), "RuntimeError": RuntimeError}
    exec(_migration_sql(mod, "upgrade"), namespace)
    namespace["upgrade"]()

    assert _rows(pg, "SELECT scope FROM security_events ORDER BY id") == [("agent",), ("agent",)]
    _rows(pg, "SELECT key, value, updated_at FROM deployment_state")  # the table exists with its columns

    # the real DeploymentStateManager runs against the seeded schema: the
    # fixture's schema name drives an asyncpg engine's search_path, patched
    # in as db_registry so the manager's sessions land on this schema.
    from letta.orm.deployment_state import DeploymentStateManager
    from sqlalchemy.ext.asyncio import create_async_engine

    uri = make_url(os.environ["LETTA_TEST_PG_URI"]).set(drivername="postgresql+asyncpg")

    async def mgr_body(method, key, value):
        from letta.orm.deployment_state import DeploymentState  # noqa: F401  (registers the mapper)

        import letta.server.db as server_db

        # one engine per call: each asyncio.run gets its own event loop, and
        # asyncpg connections are loop-bound
        call_engine = create_async_engine(uri, connect_args={"server_settings": {"search_path": pg.schema_name}})
        fake = _FakeRegistry(call_engine)
        _FakeRegistry._current = fake
        try:
            with unittest.mock.patch.object(server_db, "db_registry", fake):
                mgr = DeploymentStateManager()
                if method == "set_if_absent":
                    result = await mgr.set_if_absent(key, value)
                else:
                    await mgr.set(key, value)
                    result = None
            return result
        finally:
            _FakeRegistry._current = None
            await call_engine.dispose()

    created = asyncio.run(mgr_body("set_if_absent", "pg-gate", "on"))
    assert created is True, "set_if_absent must report creating the row"
    inserted_at = _rows(pg, "SELECT updated_at FROM deployment_state WHERE key = 'pg-gate'")[0][0]
    assert inserted_at is not None, "set_if_absent's insert must leave updated_at non-null"
    assert _rows(pg, "SELECT value FROM deployment_state WHERE key = 'pg-gate'") == [("on",)]

    second = asyncio.run(mgr_body("set_if_absent", "pg-gate", "off"))
    assert second is False, "the second set_if_absent must not claim creation"
    assert _rows(pg, "SELECT value FROM deployment_state WHERE key = 'pg-gate'") == [("on",)], "set_if_absent must not overwrite"

    pg.run("UPDATE deployment_state SET updated_at = now() - interval '1 hour' WHERE key = 'pg-gate'")
    backdated_at = _rows(pg, "SELECT updated_at FROM deployment_state WHERE key = 'pg-gate'")[0][0]
    asyncio.run(mgr_body("set", "pg-gate", "off"))
    assert _rows(pg, "SELECT value FROM deployment_state WHERE key = 'pg-gate'") == [("off",)], "set() overwrites"
    overwritten_at = _rows(pg, "SELECT updated_at FROM deployment_state WHERE key = 'pg-gate'")[0][0]
    assert overwritten_at > backdated_at, "set()'s overwrite must move updated_at past the backdated value"

    pg.run("INSERT INTO security_events (id, agent_id, organization_id, event_type, event_data, scope) "
           "VALUES ('sevt-d', NULL, NULL, 'deployment_event', '{}', 'deployment')")
    try:
        pg.run("INSERT INTO security_events (id, agent_id, organization_id, event_type, event_data, scope) "
               "VALUES ('sevt-bad', NULL, 'org-1', 'tool_executed', '{}', 'agent')")
    except Exception:
        pass
    else:
        raise AssertionError("agent-scope row without agent_id was stored (CHECK missing)")

    # the downgrade refuses while a deployment-scope row exists
    downgrade_ns = dict(namespace)
    try:
        exec(_migration_sql(mod, "downgrade"), downgrade_ns)
        downgrade_ns["downgrade"]()
    except RuntimeError as e:
        assert "deployment" in str(e) and "sevt" not in str(e)
    else:
        raise AssertionError("the downgrade did not refuse with a deployment row present")

    # it refuses on an organization-scope row too: agent_id may be NULL there,
    # and the placeholder dance could not restore NOT NULL under it. The refusal
    # names the scopes present and the schema is unchanged afterwards.
    pg.run("DELETE FROM security_events WHERE id = 'sevt-d'")
    pg.run("INSERT INTO security_events (id, agent_id, organization_id, event_type, event_data, scope) "
           "VALUES ('sevt-o', NULL, 'org-1', 'org_event', '{}', 'organization')")
    before = _rows(pg, "SELECT is_nullable FROM information_schema.columns "
                       "WHERE table_name = 'security_events' AND column_name IN ('agent_id','organization_id','scope') "
                       "ORDER BY column_name")
    try:
        org_downgrade_ns = dict(namespace)
        exec(_migration_sql(mod, "downgrade"), org_downgrade_ns)
        org_downgrade_ns["downgrade"]()
    except RuntimeError as e:
        assert "organization: 1" in str(e), str(e)
    else:
        raise AssertionError("the downgrade did not refuse with an organization-scope row present")
    after = _rows(pg, "SELECT is_nullable FROM information_schema.columns "
                      "WHERE table_name = 'security_events' AND column_name IN ('agent_id','organization_id','scope') "
                      "ORDER BY column_name")
    assert before == after, (before, after)
    pg.run("DELETE FROM security_events WHERE id = 'sevt-o'")

    # without one, the downgrade returns the table to its former shape
    exec(_migration_sql(mod, "downgrade"), downgrade_ns)
    downgrade_ns["downgrade"]()
    info = _rows(pg, "SELECT is_nullable FROM information_schema.columns "
                     "WHERE table_name = 'security_events' AND column_name IN ('agent_id','organization_id') ORDER BY column_name")
    assert info == [("NO",), ("NO",)], info
    assert _rows(pg, "SELECT 1 FROM information_schema.tables WHERE table_name = 'deployment_state'") == []
    columns = _rows(pg, "SELECT column_name FROM information_schema.columns WHERE table_name = 'security_events' AND column_name = 'scope'")
    assert columns == []


class _OpShim:
    """Just enough of alembic.op for this migration's SQL on a live connection."""

    def __init__(self, conn):
        self._conn = conn

    def create_table(self, name, *columns):
        cols = []
        pk = []
        for c in columns:
            if isinstance(c, __import__("sqlalchemy").schema.PrimaryKeyConstraint):
                # the constraint arrives unbound: its column names are still
                # in _pending_colargs (strings), not in .columns
                pk = list(getattr(c, "_pending_colargs", [])) or [col.name for col in c.columns]
                continue
            cols.append(self._col_sql(c))
        if pk:
            cols.append("PRIMARY KEY (" + ", ".join(pk) + ")")
        self._conn.run(f"CREATE TABLE {name} (" + ", ".join(cols) + ")")

    def _col_sql(self, c):
        parts = [c.name, c.type.compile(dialect=__import__("sqlalchemy").dialects.postgresql.dialect())]
        if not c.nullable:
            parts.append("NOT NULL")
        if c.server_default is not None:
            arg = c.server_default.arg
            if isinstance(arg, str):
                literal = repr(arg)  # a plain string default: quote it
            else:
                literal = arg.text if hasattr(arg, "text") else "now()"  # sa.text('now()') / func.now()
            parts.append(f"DEFAULT {literal}")
        return " ".join(parts)

    def execute(self, sql):
        if hasattr(sql, "text"):
            sql = sql.text
        self._conn.run(sql)

    def get_bind(self):
        # the migration's dialect guard and its SELECT: this shim drives a
        # Postgres connection; execute() returns a .scalar()-capable result
        conn = self._conn

        class _Result:
            def __init__(self, rows):
                self._rows = rows

            def scalar(self):
                return self._rows[0][0] if self._rows else None

            def __iter__(self):
                return iter(self._rows)

        class _Bind:
            dialect = type("_Dialect", (), {})()
            dialect.name = "postgresql"

            @staticmethod
            def execute(statement):
                sql = statement.text if hasattr(statement, "text") else str(statement)
                return _Result(conn.run(sql))

        return _Bind()

    def add_column(self, table, column):
        self._conn.run(f"ALTER TABLE {table} ADD COLUMN " + self._col_sql(column))

    def create_check_constraint(self, name, table, condition):
        self._conn.run(f"ALTER TABLE {table} ADD CONSTRAINT {name} CHECK ({condition})")

    def alter_column(self, table, column, nullable):
        nullness = "DROP NOT NULL" if nullable else "SET NOT NULL"
        self._conn.run(f"ALTER TABLE {table} ALTER COLUMN {column} {nullness}")

    def drop_constraint(self, name, table, type_):
        self._conn.run(f"ALTER TABLE {table} DROP CONSTRAINT {name}")

    def drop_column(self, table, column):
        self._conn.run(f"ALTER TABLE {table} DROP COLUMN {column}")

    def drop_table(self, name):
        self._conn.run(f"DROP TABLE {name}")


# ---- a failed deployment-scope write logs at ERROR ----


class _BrokenRegistry:
    """A registry whose sessions always fail — the write cannot succeed."""

    def async_session(self):
        import contextlib

        @contextlib.asynccontextmanager
        async def _ctx():
            raise RuntimeError("database unavailable")
            yield

        return _ctx()


def test_a_failed_deployment_scope_write_logs_at_error(caplog):
    import letta.security.audit as audit_mod
    import letta.server.db as server_db
    from letta.security.audit import AuditLogger, audit_log

    with unittest.mock.patch.object(server_db, "db_registry", _BrokenRegistry()):
        with caplog.at_level("ERROR"):

            async def body():
                await audit_log(AuditLogger(), event_type="deployment_event", event_data={"x": 1}, scope="deployment", attribution=Attribution.NO_API_PRINCIPAL)

            asyncio.run(body())
    errors = [r for r in caplog.records if r.levelno == 40]
    assert errors, "no ERROR record for the failed deployment write"
    assert "deployment_event" in errors[-1].getMessage()
    assert "x" not in errors[-1].getMessage(), "the ERROR line must not carry event data"
    assert audit_mod.get_audit_write_failures() > 0


def test_an_agent_scope_failure_keeps_the_warning(caplog):
    import letta.server.db as server_db
    from letta.security.audit import AuditLogger, audit_log

    with unittest.mock.patch.object(server_db, "db_registry", _BrokenRegistry()):
        with caplog.at_level("WARNING"):

            async def body():
                await audit_log(AuditLogger(), agent_id="agent-1", actor=None, event_type="tool_executed", event_data={}, scope="agent", attribution=Attribution.NO_API_PRINCIPAL)

            asyncio.run(body())
    warnings = [r for r in caplog.records if r.levelno == 30]
    assert warnings, "no WARNING record for the failed agent-scope write"
    assert not [r for r in caplog.records if r.levelno == 40]


def test_an_empty_event_type_writes_nothing_and_counts_as_a_failure(registry, caplog):
    import letta.security.audit as audit_mod
    from letta.orm.security_event import SecurityEvent
    from letta.security.audit import AuditLogger, audit_log
    from letta.server.db import db_registry
    from sqlalchemy import select

    with unittest.mock.patch("letta.server.db.db_registry", _FakeRegistry(registry)):
        with pytest.raises(ValueError):
            asyncio.run(AuditLogger().log(agent_id="agent-1", organization_id="org-1", event_type="", event_data={}))

        with caplog.at_level("WARNING"):
            asyncio.run(audit_log(AuditLogger(), agent_id="agent-1", event_type="", event_data={}, attribution=Attribution.NO_API_PRINCIPAL))

    async def count_rows():
        async with db_registry.async_session() as session:
            return len((await session.execute(select(SecurityEvent))).scalars().all())

    assert asyncio.run(count_rows()) == 0, "an untyped event must not be written"
    assert audit_mod.get_audit_write_failures() >= 1, "the empty event_type counts as a failed write"
    warnings = [r for r in caplog.records if r.levelno == 30]
    assert warnings, "the audit_log helper logged the ValueError as a failed write"
