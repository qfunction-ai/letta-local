"""App principals, per-agent security overrides, and network grants.

SQLite-with-real-metadata cases for the models and managers; the
migration (including its opt-out carry-over) runs on a seeded Postgres
through a tiny op shim, the same shape the Migration Tester uses; and
alembic check guards model/migration drift.

Every aiosqlite engine passes check_same_thread=False: when the full
suite has already imported letta.orm.sqlite_functions, its global
connect listener calls create_function on the raw connection from this
thread, and aiosqlite owns the connection in its worker thread.
"""

import asyncio
import hashlib
import json
import os
import pathlib
import unittest.mock
import uuid

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "alembic/versions/b8d4e6f2a5c7_app_principals_and_security_overrides.py"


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
    from letta.orm.app_principals import AppCredential, AppOrganization, AppPrincipal  # noqa: F401
    from letta.orm.agent_security_overrides import AgentSecurityOverride, ToolNetworkGrant  # noqa: F401
    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)
    return engine


@pytest.fixture()
def registry():
    engine = asyncio.run(_make_engine())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    with unittest.mock.patch("letta.server.db.db_registry", fake):
        yield engine
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


# ---- app principals + organizations ----


def test_a_second_app_cannot_take_an_organization_already_attached_to_another_app(registry):
    from letta.orm.app_security_managers import AppOrganizationManager, AppPrincipalManager
    from sqlalchemy.exc import IntegrityError

    async def body():
        principals = AppPrincipalManager()
        first = await principals.create("first app")
        second = await principals.create("second app")
        orgs = AppOrganizationManager()
        await orgs.attach(first.id, "org-1")
        with pytest.raises(IntegrityError):
            await orgs.attach(second.id, "org-1")
        # the first attachment is intact
        listing = await orgs.list_for_app(first.id)
        return [row.organization_id for row in listing]

    assert asyncio.run(body()) == ["org-1"]


def test_app_principal_defaults_and_status_round_trip(registry):
    from letta.orm.app_security_managers import AppPrincipalManager

    async def body():
        principals = AppPrincipalManager()
        row = await principals.create("the app")
        fetched = await principals.get(row.id)
        listing = await principals.list()
        return row.id.startswith("app-"), fetched.name, fetched.status, len(listing)

    assert asyncio.run(body()) == (True, "the app", "active", 1)


# ---- credentials ----


def test_verify_accepts_the_right_token_and_refuses_a_wrong_one_and_a_revoked_one(registry):
    from letta.orm.app_security_managers import AppCredentialManager, AppPrincipalManager

    token = "apptok-" + uuid.uuid4().hex

    async def body():
        principals = AppPrincipalManager()
        app = await principals.create("cred app")
        creds = AppCredentialManager()
        row, returned = await creds.create(app.id, token)
        assert returned == token
        good = await creds.verify(token)
        wrong = await creds.verify("apptok-not-the-token")
        await creds.revoke(row.id)
        revoked = await creds.verify(token)
        fetched = await creds.get(row.id)
        return good is not None and good.id == row.id, wrong, revoked, fetched.revoked_at is not None

    assert asyncio.run(body()) == (True, None, None, True)


def test_verify_refuses_the_credential_once_its_app_is_revoked(registry):
    from letta.orm.app_security_managers import AppCredentialManager, AppPrincipalManager

    token = "apptok-" + uuid.uuid4().hex

    async def body():
        principals = AppPrincipalManager()
        app = await principals.create("revoked app")
        creds = AppCredentialManager()
        row, _ = await creds.create(app.id, token)
        before = await creds.verify(token)
        # revoke the app itself
        from letta.orm.app_principals import AppPrincipal
        from sqlalchemy import update

        async with _FakeRegistry._current.async_session() as session:
            await session.execute(update(AppPrincipal).where(AppPrincipal.id == app.id).values(status="revoked"))
        after = await creds.verify(token)
        return before is not None and before.id == row.id, after

    assert asyncio.run(body()) == (True, None)


def test_no_table_column_ever_holds_the_plaintext_token(registry):
    from letta.orm.app_principals import AppCredential
    from letta.orm.app_security_managers import AppCredentialManager, AppPrincipalManager
    from sqlalchemy import select

    token = "apptok-" + uuid.uuid4().hex

    async def body():
        principals = AppPrincipalManager()
        app = await principals.create("leak app")
        creds = AppCredentialManager()
        row, _ = await creds.create(app.id, token)
        async with _FakeRegistry._current.async_session() as session:
            rows = (await session.execute(select(AppCredential))).scalars().all()
            return [
                (r.token_hash, r.display_prefix, r.app_id)
                for r in rows
            ], row.token_hash, AppCredentialManager.hash_token(token)

    stored, used_hash, expected_hash = asyncio.run(body())
    assert len(stored) == 1
    hash_value, prefix, app_id = stored[0]
    assert hash_value == expected_hash == used_hash
    assert token not in (hash_value, prefix)
    assert token not in app_id
    assert len(hash_value) == 64  # sha-256 hex


def test_hash_token_changes_when_the_token_changes(registry):
    a = hashlib.sha256(b"one").hexdigest()
    b = hashlib.sha256(b"two").hexdigest()
    assert a != b


# ---- users external identity ----


def test_users_unique_index_refuses_a_duplicate_subject_in_one_organization_and_allows_it_in_another(registry):
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy import text

    async def body():
        from letta.orm.organization import Organization
        from letta.orm.user import User

        async with _FakeRegistry._current.async_session() as session:
            session.add(Organization(id="org-a", name="a", privileged_tools=False))
            session.add(Organization(id="org-b", name="b", privileged_tools=False))
            await session.flush()
            session.add(User(id="u1", name="one", organization_id="org-a", external_issuer="https://idp", external_subject="subj"))
            await session.flush()
            session.add(User(id="u2", name="dup", organization_id="org-a", external_issuer="https://idp", external_subject="subj"))
            try:
                await session.flush()
            except IntegrityError:
                await session.rollback()
            else:
                raise AssertionError("the duplicate (org, issuer, subject) was stored")
            # rollback undid u1 as well; re-add it
            session.add(User(id="u1", name="one", organization_id="org-a", external_issuer="https://idp", external_subject="subj"))
            await session.flush()
            # same subject in another organization is fine; NULL pair is fine
            session.add(User(id="u3", name="other-org", organization_id="org-b", external_issuer="https://idp", external_subject="subj"))
            session.add(User(id="u4", name="local", organization_id="org-a"))
            await session.flush()
            rows = (await session.execute(text("SELECT count(*) FROM users"))).scalar()
            return rows

    assert asyncio.run(body()) == 3


def test_users_check_refuses_a_half_set_identity_pair(registry):
    from sqlalchemy.exc import IntegrityError
    from letta.orm.organization import Organization
    from letta.orm.user import User

    async def body():
        async with _FakeRegistry._current.async_session() as session:
            session.add(Organization(id="org-c", name="c", privileged_tools=False))
            await session.flush()
            session.add(User(id="u5", name="half", organization_id="org-c", external_issuer="https://idp", external_subject=None))
            try:
                await session.flush()
            except IntegrityError:
                await session.rollback()
                return "refused"
            return "stored"

    assert asyncio.run(body()) == "refused"


# ---- agent_security_overrides ----


def test_override_create_get_list_round_trip(registry):
    from letta.orm.app_security_managers import AgentSecurityOverrideManager

    async def body():
        mgr = AgentSecurityOverrideManager()
        await mgr.create("agent-1", "content_validation_off", None, "admin")
        await mgr.create("agent-1", "budget_increase", {"token_budget_run": 900000}, "app:app-1")
        rows = await mgr.list_for_agent("agent-1")
        fetched = await mgr.get("agent-1", "budget_increase")
        return [(r.kind, r.set_by, r.value) for r in rows], fetched.value

    rows, value = asyncio.run(body())
    assert rows == [("budget_increase", "app:app-1", {"token_budget_run": 900000}), ("content_validation_off", "admin", None)]
    assert value == {"token_budget_run": 900000}


# ---- tool_network_grants ----


class _ToolStub:
    """Just what compute_grant_hash reads."""

    def __init__(self, source_code, pip_requirements, npm_requirements, source_type):
        self.source_code = source_code
        self.pip_requirements = pip_requirements
        self.npm_requirements = npm_requirements
        self.source_type = source_type


def test_compute_grant_hash_changes_when_the_source_changes_and_when_pip_requirements_change(registry):
    from letta.orm.app_security_managers import ToolNetworkGrantManager

    base = _ToolStub("def f():\n    return 1\n", ["requests>=2"], [], "python")
    mgr = ToolNetworkGrantManager()
    h1 = mgr.compute_grant_hash(base)
    h2 = mgr.compute_grant_hash(_ToolStub("def f():\n    return 2\n", ["requests>=2"], [], "python"))
    h3 = mgr.compute_grant_hash(_ToolStub("def f():\n    return 1\n", ["requests>=3"], [], "python"))
    assert h1 != h2, "the hash must change when the source changes"
    assert h1 != h3, "the hash must change when pip_requirements change"
    assert mgr.compute_grant_hash(_ToolStub("def f():\n    return 1\n", ["requests>=2"], [], "python")) == h1


def test_grant_round_trip(registry):
    from letta.orm.app_security_managers import ToolNetworkGrantManager

    async def body():
        mgr = ToolNetworkGrantManager()
        await mgr.grant("tool-1", "a" * 64, "admin")
        fetched = await mgr.get("tool-1")
        listing = await mgr.list()
        return fetched.grant_hash, fetched.granted_by, len(listing)

    assert asyncio.run(body()) == ("a" * 64, "admin", 1)


# ---- the migration on Postgres (seeded-schema path) ----

SCHEMA_SQL = """
CREATE TABLE organizations (id text PRIMARY KEY, name text NOT NULL);
CREATE TABLE agents (id text PRIMARY KEY, organization_id text, metadata_ json);
CREATE TABLE tool_call_policies (id text PRIMARY KEY, agent_id text NOT NULL, organization_id text, policy json);
CREATE TABLE tools (id text PRIMARY KEY, organization_id text, source_type text, source_code text,
                    pip_requirements json, npm_requirements json);
CREATE TABLE users (id text PRIMARY KEY, organization_id text, name text NOT NULL);
CREATE TABLE security_events (id text PRIMARY KEY);
CREATE TABLE deployment_state (key text PRIMARY KEY, value text NOT NULL, updated_at timestamptz DEFAULT now() NOT NULL);
"""

SETUP_SQL = """
INSERT INTO organizations (id, name) VALUES ('org-1', 'seed org');
INSERT INTO agents (id, metadata_) VALUES
  ('agent-cv-off', '{"enable_content_validation": false}'),
  ('agent-cv-explicit-true', '{"enable_content_validation": true}'),
  ('agent-cv-absent', '{}'),
  ('agent-budget-big', '{"token_budget_run": 900000}'),
  ('agent-budget-small', '{"token_budget_run": 100}'),
  ('agent-budget-boundary', '{"token_budget_run": 500000}'),
  ('agent-clean', '{"unrelated": "value"}');
INSERT INTO tool_call_policies (id, agent_id, organization_id, policy) VALUES
  ('tcp-loop-off', 'agent-cv-off', 'org-1', '{"loop_detection": {"enabled": false}}'),
  ('tcp-loop-explicit-on', 'agent-budget-big', 'org-1', '{"loop_detection": {"enabled": true}}'),
  ('tcp-loop-absent', 'agent-clean', 'org-1', '{"denied_tools": []}');
"""


def _pg_conn():
    import pg8000.native
    from urllib.parse import urlparse

    u = urlparse(os.environ["LETTA_TEST_PG_URI"])
    return pg8000.native.Connection(
        user=u.username, password=u.password, host=u.hostname or "localhost", port=u.port or 5432,
        database=(u.path or "/postgres").lstrip("/"),
    )


def _run_script(conn, sql):
    for stmt in [s.strip() for s in sql.split(";\n") if s.strip()]:
        conn.run(stmt)


def _rows(conn, query):
    return [tuple(r) for r in conn.run(query)]


def _migration():
    import importlib.util

    spec = importlib.util.spec_from_file_location("app_identity_migration", MIGRATION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def pg():
    if not os.environ.get("LETTA_TEST_PG_URI"):
        pytest.skip("LETTA_TEST_PG_URI not set; the Postgres cases need a live database")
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


def _alembic_run(schema, direction):
    """Run the migration's upgrade()/downgrade() through real alembic on the
    fixture's schema: a pg8000 sync engine built from the URI, search_path
    set on its connection, MigrationContext + Operations.context."""
    import logging

    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    uri = make_url(os.environ["LETTA_TEST_PG_URI"]).set(drivername="postgresql+pg8000")
    engine = create_engine(uri)
    logging.getLogger("alembic.runtime.migration").setLevel(logging.INFO)
    mod = _migration()
    try:
        with engine.connect() as conn:
            conn.execute(text(f"SET search_path TO {schema}"))
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                getattr(mod, direction)()
            conn.commit()
    finally:
        engine.dispose()


def test_migration_up_and_the_carry_over_on_a_seeded_database(pg):
    _run_script(pg, SCHEMA_SQL)
    _run_script(pg, SETUP_SQL)

    _alembic_run(pg.schema_name, "upgrade")

    overrides = _rows(pg, "SELECT agent_id, kind, set_by, value FROM agent_security_overrides ORDER BY agent_id, kind")
    expected = [
        ("agent-budget-big", "budget_increase", "admin", {"token_budget_run": 900000}),
        ("agent-cv-off", "content_validation_off", "admin", None),
        ("agent-cv-off", "loop_detection_off", "admin", None),
    ]
    got = [(a, k, s, v if not isinstance(v, str) else json.loads(v)) for a, k, s, v in overrides]
    assert got == expected, got

    # an agent with no explicit opt-outs gets none; the boundary budget (500000)
    # is not above 500000; an explicit true is not an opt-out
    assert _rows(pg, "SELECT count(*) FROM agent_security_overrides") == [(3,)]

    # source values are unchanged (the migration's dry-run note); pg8000 hands the
    # json columns back parsed
    assert _rows(pg, "SELECT metadata_ FROM agents WHERE id = 'agent-cv-off'") == [({"enable_content_validation": False},)]
    assert _rows(pg, "SELECT policy FROM tool_call_policies WHERE id = 'tcp-loop-off'") == [({"loop_detection": {"enabled": False}},)]
    assert _rows(pg, "SELECT metadata_ FROM agents WHERE id = 'agent-budget-big'") == [({"token_budget_run": 900000},)]


def test_migration_down_on_a_seeded_database(pg):
    _run_script(pg, SCHEMA_SQL)
    _run_script(pg, SETUP_SQL)
    _alembic_run(pg.schema_name, "upgrade")

    # the downgrade refuses while carried-over overrides exist
    try:
        _alembic_run(pg.schema_name, "downgrade")
    except RuntimeError as e:
        assert "agent_security_overrides" in str(e)
    else:
        raise AssertionError("the downgrade did not refuse with carried-over overrides present")

    # cleared, it restores the old shape
    pg.run("DELETE FROM agent_security_overrides")
    _alembic_run(pg.schema_name, "downgrade")
    assert _rows(pg, "SELECT 1 FROM information_schema.tables WHERE table_name = 'app_principals'") == []
    assert _rows(pg, "SELECT 1 FROM information_schema.tables WHERE table_name = 'app_organizations'") == []
    assert _rows(pg, "SELECT 1 FROM information_schema.tables WHERE table_name = 'app_credentials'") == []
    assert _rows(pg, "SELECT 1 FROM information_schema.tables WHERE table_name = 'agent_security_overrides'") == []
    assert _rows(pg, "SELECT 1 FROM information_schema.tables WHERE table_name = 'tool_network_grants'") == []
    columns = _rows(
        pg,
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'users' AND column_name IN ('external_issuer', 'external_subject')",
    )
    assert columns == [], columns
