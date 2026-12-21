"""Shared fixtures and helpers for the deployment preflight / maintenance
tests (v0.16.44): the fresh-Postgres factory fixture and the small SQL /
CLI helpers both test modules use. Lives here so no test module imports
from another test module."""

import os
import pathlib
import time
import uuid
from urllib.parse import urlparse

import pytest
from sqlalchemy import create_engine, text
from typer.testing import CliRunner

from letta.cli.deployment_cli import (  # noqa: F401 — re-exported for the test modules
    KEY_CHECK_PROBE,
    KEY_CHECK_STATE_KEY,
    PREFLIGHT_LOCK_KEY,
)
from letta.settings import settings

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _modules_that_bind_the_registry():
    """The modules that hold a name for the registry.

    A rig patches each of them BY NAME, so a rig that leaks its
    patches hands its database to the next test. The list is derived
    from the tree, so a new binder is picked up automatically.
    """
    import pathlib as _pathlib
    import re

    root = _pathlib.Path(__file__).resolve().parents[2] / "letta"
    pattern = re.compile(r"^\s*from letta\.server\.db import .*\bdb_registry\b", re.M)
    found = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        try:
            text = path.read_text()
        except Exception:
            continue
        if not pattern.search(text):
            continue
        rel = path.relative_to(root.parent).with_suffix("")
        found.append(".".join(rel.parts))
    return found


@pytest.fixture(autouse=True)
def _the_tracing_globals_do_not_outlive_the_test():
    """The tracing globals do not outlive the test that set them.

    `letta.otel.tracing` keeps a module-global tracer and an
    "is tracing initialized" flag, and `letta.server.rest_api.
    dependencies` keeps its own name for the tracer. A test that
    initializes tracing, or that replaces the tracer, leaves those
    globals set for the rest of the session - so the next test's app
    inherits them (a tracing middleware that was mounted on another
    app's singleton, a tracer that is not the one the test patched).

    The globals are restored after every test, so a test that touches
    them does not decide what the next one sees.
    """
    import importlib

    saved = {}
    for name in ("letta.otel.tracing", "letta.server.rest_api.dependencies"):
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        for attr in ("tracer", "_is_tracing_initialized"):
            if hasattr(module, attr):
                saved[(name, attr)] = getattr(module, attr)

    yield

    for (name, attr), value in saved.items():
        try:
            module = importlib.import_module(name)
            setattr(module, attr, value)
        except Exception:
            pass


@pytest.fixture(autouse=True)
def _the_registry_does_not_outlive_the_test():
    """The registry does not outlive the test that set it.

    The sqlite rigs set the registry GLOBAL (`_FakeRegistry._current`)
    and patch it BY MODULE NAME. A rig that outlives its test hands
    its database to the next test's app - and a test that builds its
    own app (the tracing test) then reads the rig's empty tables.

    Both are restored after every test: the global is reset, and every
    module's name for the registry is put back. A rig that leaks its
    patches therefore cannot leak into the next one.
    """
    import importlib

    saved = {}
    for name in _modules_that_bind_the_registry():
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(module, "db_registry"):
            saved[name] = module.db_registry

    yield

    try:
        from tests.security.test_audit_attribution import _FakeRegistry

        _FakeRegistry._current = None
    except Exception:
        pass
    for name, value in saved.items():
        try:
            module = importlib.import_module(name)
            module.db_registry = value
        except Exception:
            pass


KEY_RIGHT = "preflight-test-key-abcdefghijklmnopqrstuvwxyz0123456789"
KEY_WRONG = "preflight-wrong-key-abcdefghijklmnopqrstuvwxyz0123"
PLAINTEXT_VALUE = "plain-do-not-print-this-value-anywhere"
# an unmarked base64 blob that fails to decrypt (salt+iv+tag-sized garbage)
AMBIGUOUS_VALUE = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"


def _pg_base():
    return os.environ.get("LETTA_TEST_PG_URI")


def _pg_parts():
    u = urlparse(_pg_base())
    return {
        "user": u.username or "postgres",
        "password": u.password or "",
        "host": u.hostname or "localhost",
        "port": u.port or 5432,
    }


def _uri_for(dbname):
    p = _pg_parts()
    return f"postgresql://{p['user']}:{p['password']}@{p['host']}:{p['port']}/{dbname}"


def _install_db(monkeypatch, plain_uri):
    """Run a real `alembic upgrade head` against the fresh database and
    repoint the app's engine globals and settings at it."""
    from alembic.config import Config

    from alembic import command

    monkeypatch.setattr(settings, "pg_uri", plain_uri)
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.config_file_name = None  # keep alembic from reconfiguring logging
    command.upgrade(cfg, "head")

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    import letta.server.db as dbmod
    from letta.database_utils import get_database_uri_for_context

    async_uri = get_database_uri_for_context(plain_uri, "async")
    # NullPool: asyncpg connections are event-loop-bound, and these tests
    # run the CLI several times in one process (each run is its own
    # asyncio.run loop, and the concurrency test runs two loops at once) —
    # a shared pool would hand out connections bound to a dead loop.
    new_engine = create_async_engine(async_uri, poolclass=NullPool)
    new_factory = async_sessionmaker(new_engine, class_=AsyncSession, expire_on_commit=False, autocommit=False, autoflush=False)
    monkeypatch.setattr(dbmod, "engine", new_engine)
    monkeypatch.setattr(dbmod, "async_session_factory", new_factory)


@pytest.fixture()
def fresh_pg(monkeypatch):
    base = _pg_base()
    if not base:
        pytest.skip("LETTA_TEST_PG_URI not set (the Migration Tester job and local preflight runs set it)")
    import pg8000.native as pg8000

    p = _pg_parts()
    admin = pg8000.Connection(user=p["user"], password=p["password"], host=p["host"], port=p["port"], database="postgres")
    created = []

    def make():
        dbname = "pf_" + uuid.uuid4().hex[:12]
        admin.run(f"CREATE DATABASE {dbname}")
        created.append(dbname)
        plain = _uri_for(dbname)
        _install_db(monkeypatch, plain)
        return plain

    yield make

    for dbname in created:
        admin.run(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = :d AND pid <> pg_backend_pid()",
            d=dbname,
        )
        admin.run(f"DROP DATABASE {dbname}")
    admin.close()


def _sync_engine(plain_uri):
    from letta.database_utils import get_database_uri_for_context

    return create_engine(get_database_uri_for_context(plain_uri, "sync"))


def _seed(plain_uri, statements):
    """Run INSERTs (or any SQL) with FK triggers disabled, so seed rows need
    no parent rows."""
    engine = _sync_engine(plain_uri)
    with engine.connect() as conn:
        conn.execute(text("SET session_replication_role = replica"))
        for stmt in statements:
            conn.execute(text(stmt))
        conn.commit()
    engine.dispose()


def _table_rows(plain_uri, table, columns, order_by="id"):
    engine = _sync_engine(plain_uri)
    with engine.connect() as conn:
        rows = conn.execute(text(f"SELECT {', '.join(columns)} FROM {table} ORDER BY {order_by}")).all()
    engine.dispose()
    return rows


_ENC_COLS = {
    "agent_environment_variables": ["value_enc"],
    "sandbox_environment_variables": ["value_enc"],
    "providers": ["api_key_enc", "access_key_enc"],
    "mcp_server": ["token_enc", "custom_headers_enc", "token", "custom_headers"],
    "mcp_oauth": [
        "authorization_code_enc",
        "access_token_enc",
        "refresh_token_enc",
        "client_secret_enc",
        "authorization_code",
        "access_token",
        "refresh_token",
        "client_secret",
    ],
}


def _snapshot(plain_uri):
    """Everything preflight could touch: every secret-table column plus the
    whole deployment_state table."""
    engine = _sync_engine(plain_uri)
    data = {}
    with engine.connect() as conn:
        for table, columns in _ENC_COLS.items():
            data[table] = conn.execute(text(f"SELECT id, {', '.join(columns)} FROM {table} ORDER BY id")).all()
        data["deployment_state"] = conn.execute(text("SELECT key, value, updated_at FROM deployment_state ORDER BY key")).all()
    engine.dispose()
    return data


def _run_preflight():
    from letta.main import app

    runner = CliRunner()
    return runner.invoke(app, ["deployment", "preflight"])


def _wait_for_log(caplog, fragment, timeout=30.0):
    """Poll captured records until one contains fragment (fail otherwise)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if any(fragment in record.getMessage() for record in caplog.records):
            return
        time.sleep(0.1)
    raise AssertionError(f"log fragment not seen within {timeout}s: {fragment}")


async def ensure_default_actor():
    """The migrations create the schema, not the default organization and
    actor — those are the server's startup job. Create them the way the
    startup does so the manager calls have a real actor. Shared by the
    preflight tests and the Postgres-routed route tests."""
    from sqlalchemy import select

    from letta.orm.organization import Organization as OrganizationModel
    from letta.server.db import db_registry
    from letta.services.user_manager import UserManager

    org_id = "org-00000000-0000-4000-8000-000000000000"
    async with db_registry.async_session() as session:
        exists = (
            await session.execute(select(OrganizationModel).where(OrganizationModel.id == org_id))
        ).scalar_one_or_none()
        if exists is None:
            session.add(OrganizationModel(id=org_id, name="default_org", privileged_tools=False))
            await session.commit()
    return await UserManager().create_default_actor_async(org_id=org_id)
