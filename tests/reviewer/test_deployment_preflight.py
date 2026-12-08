"""`letta deployment preflight` and the read-only server-side key check.

Preflight runs on Postgres only (anything else skips, exit 0; so does a
missing key) inside a fixed-key advisory lock held on a dedicated
connection: it classifies the stored secrets first (read-only, reusing
secrets_cli's scan), checks the deployment_state row `encryption_key_check`
(present: it must decrypt with the resolved key; absent: up to five marked
rows per table are decrypted as a spot check), refuses ambiguous rows with
exit 3 before any write, rewrites plaintext and legacy rows, and writes
the check row last — so a re-run with a valid check row and nothing to
rewrite makes zero writes. Exit codes: 0 ok/skip, 2 key mismatch,
3 ambiguous, 4 lock timeout, 1 other.

The tests create a fresh database each (CREATE/DROP DATABASE), run a real
`alembic upgrade head` on it, repoint the app's engine globals at it, and
invoke the real CLI through CliRunner. They need Postgres: set
LETTA_TEST_PG_URI to a postgresql:// URI (the Migration Tester variable);
without it only the SQLite-skip and static tests run.
"""

import logging
import os
import pathlib
import sys
import time
import uuid
from urllib.parse import urlparse

import pytest
from sqlalchemy import create_engine, text
from typer.testing import CliRunner

from letta.cli.deployment_cli import KEY_CHECK_PROBE, KEY_CHECK_STATE_KEY, PREFLIGHT_LOCK_KEY
from letta.helpers.crypto_utils import CryptoUtils
from letta.settings import settings

ROOT = pathlib.Path(__file__).resolve().parents[2]

KEY_RIGHT = "preflight-test-key-abcdefghijklmnopqrstuvwxyz0123456789"
KEY_WRONG = "preflight-wrong-key-abcdefghijklmnopqrstuvwxyz0123"
PLAINTEXT_VALUE = "plain-do-not-print-this-value-anywhere"
# an unmarked base64 blob that fails to decrypt (salt+iv+tag-sized garbage)
AMBIGUOUS_VALUE = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"


@pytest.fixture(autouse=True)
def _fast_pbkdf2(monkeypatch):
    monkeypatch.setattr(CryptoUtils, "PBKDF2_ITERATIONS", 1000)


@pytest.fixture(autouse=True)
def _clean_key_state(monkeypatch):
    """Every test runs with a deterministic key delivered through the
    environment (key source: env)."""
    monkeypatch.setattr(settings, "encryption_key_file", None)
    monkeypatch.setattr(settings, "encryption_key", KEY_RIGHT)
    monkeypatch.setenv("LETTA_ENCRYPTION_KEY", KEY_RIGHT)
    monkeypatch.delenv("LETTA_ENCRYPTION_KEY_FILE", raising=False)
    yield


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
    from alembic import command
    from alembic.config import Config

    monkeypatch.setattr(settings, "pg_uri", plain_uri)
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.config_file_name = None  # keep alembic from reconfiguring logging
    command.upgrade(cfg, "head")

    import letta.server.db as dbmod
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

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


# ---- the tests ----


def test_an_empty_database_gets_the_check_row(fresh_pg, caplog):
    uri = fresh_pg()
    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 0, (result.stdout, result.stderr)
    stored = _table_rows(uri, "deployment_state", ["key", "value"], order_by="key")
    assert [row[0] for row in stored] == [KEY_CHECK_STATE_KEY]
    assert CryptoUtils.decrypt(stored[0][1]) == KEY_CHECK_PROBE
    assert "wrote the encryption key check row" in caplog.text


def test_the_right_key_is_ok_and_a_second_run_makes_zero_writes(fresh_pg):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES "
            f"('aev-1', 'org-seed', 'agent-seed', 'TOKEN', 'placeholder', '{CryptoUtils.encrypt('real-secret-1')}')",
        ],
    )
    first = _run_preflight()
    assert first.exit_code == 0, (first.stdout, first.stderr)
    after_first = _snapshot(uri)
    second = _run_preflight()
    assert second.exit_code == 0, (second.stdout, second.stderr)
    assert _snapshot(uri) == after_first


def test_the_wrong_key_exits_2_and_writes_nothing(fresh_pg, caplog):
    uri = fresh_pg()
    # the check row, encrypted under the WRONG key
    monkey_wrong = pytest.MonkeyPatch()
    monkey_wrong.setattr(settings, "encryption_key", KEY_WRONG)
    wrong_value = CryptoUtils.encrypt(KEY_CHECK_PROBE)
    monkey_wrong.undo()
    _seed(uri, [f"INSERT INTO deployment_state (key, value) VALUES ('{KEY_CHECK_STATE_KEY}', '{wrong_value}')"])
    before = _snapshot(uri)

    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 2
    assert "not the key the database was encrypted with" in caplog.text
    assert "key source: env" in caplog.text
    assert _snapshot(uri) == before


def test_a_marked_row_under_the_wrong_key_exits_2_with_zero_writes(fresh_pg):
    uri = fresh_pg()
    # a marked row encrypted under the WRONG key, run with the right one
    monkey_wrong = pytest.MonkeyPatch()
    monkey_wrong.setattr(settings, "encryption_key", KEY_WRONG)
    marked_wrong = CryptoUtils.encrypt("stale-secret")
    monkey_wrong.undo()
    _seed(
        uri,
        [
            f"INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-w', 'org-seed', 'agent-seed', 'TOKEN', 'placeholder', '{marked_wrong}')",
        ],
    )
    before = _snapshot(uri)
    result = _run_preflight()
    assert result.exit_code == 2
    assert _snapshot(uri) == before


def test_without_a_check_row_marked_rows_decide_and_the_check_is_written(fresh_pg):
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES "
            f"('aev-m', 'org-seed', 'agent-seed', 'TOKEN', 'placeholder', '{CryptoUtils.encrypt('already-encrypted')}')",
        ],
    )
    result = _run_preflight()
    assert result.exit_code == 0, (result.stdout, result.stderr)
    stored = _table_rows(uri, "deployment_state", ["key", "value"], order_by="key")
    assert [row[0] for row in stored] == [KEY_CHECK_STATE_KEY]


def test_ambiguous_rows_exit_3_with_zero_writes_and_no_check_row(fresh_pg, caplog):
    uri = fresh_pg()
    _seed(
        uri,
        [
            f"INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-amb', 'org-seed', 'agent-seed', 'TOKEN', 'placeholder', '{AMBIGUOUS_VALUE}')",
        ],
    )
    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 3
    assert "agent_environment_variables.value_enc id=aev-amb" in caplog.text
    stored = _table_rows(uri, "deployment_state", ["key"], order_by="key")
    assert stored == []  # no check row
    rows = _table_rows(uri, "agent_environment_variables", ["value_enc"])
    assert rows[0][0] == AMBIGUOUS_VALUE  # unchanged


def test_plaintext_and_legacy_rows_are_reencrypted_then_the_check_is_written(fresh_pg):
    uri = fresh_pg()
    _seed(
        uri,
        [
            # plaintext in the encrypted column
            f"INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-p', 'org-seed', 'agent-seed', 'TOKEN', 'ph', '{PLAINTEXT_VALUE}')",
            # legacy plaintext beside an empty encrypted column (a "move")
            "INSERT INTO mcp_server (id, organization_id, server_name, server_type, token) VALUES ('mcp-1', 'org-seed', 'srv', 'sse', 'legacy-token')",
        ],
    )
    result = _run_preflight()
    assert result.exit_code == 0, (result.stdout, result.stderr)
    env_rows = _table_rows(uri, "agent_environment_variables", ["value_enc"])
    assert env_rows[0][0].startswith("enc:v1:")
    assert CryptoUtils.decrypt(env_rows[0][0]) == PLAINTEXT_VALUE
    mcp_rows = _table_rows(uri, "mcp_server", ["token", "token_enc"])
    assert mcp_rows[0][0] is None  # legacy copy cleared
    assert mcp_rows[0][1].startswith("enc:v1:")
    assert CryptoUtils.decrypt(mcp_rows[0][1]) == "legacy-token"
    stored = _table_rows(uri, "deployment_state", ["key"], order_by="key")
    assert [row[0] for row in stored] == [KEY_CHECK_STATE_KEY]


def test_two_thousand_rows_log_progress(fresh_pg, caplog):
    uri = fresh_pg()
    values = ", ".join(f"('aev-b{i}', 'org-seed', 'agent-seed', 'K{i}', 'ph', '{PLAINTEXT_VALUE}')" for i in range(2000))
    _seed(uri, [f"INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES {values}"])
    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 0, (result.stdout, result.stderr)
    progress_lines = [r.getMessage() for r in caplog.records if "re-encrypted" in r.getMessage() and "rows so far" in r.getMessage()]
    assert len(progress_lines) >= 20  # 2000 rows / every 100
    assert any("2000 rows so far" in line for line in progress_lines)
    rows = _table_rows(uri, "agent_environment_variables", ["value_enc"])
    assert all(row[0].startswith("enc:v1:") for row in rows)


def test_two_concurrent_preflights_one_waits_both_exit_0(fresh_pg, tmp_path):
    """Two real CLI processes race on the same database while the lock is
    held: both log the waiting line, and after the lock is released both
    exit 0."""
    uri = fresh_pg()
    import pg8000.native as pg8000

    p = _pg_parts()
    # advisory locks are per-database: hold the lock in the SAME database
    # the preflight will use (the fresh one)
    holder = pg8000.Connection(user=p["user"], password=p["password"], host=p["host"], port=p["port"], database=urlparse(uri).path.lstrip("/"))
    holder.run("SELECT pg_try_advisory_lock(CAST(:k AS bigint))", k=PREFLIGHT_LOCK_KEY)

    import subprocess

    env = dict(os.environ)
    env["LETTA_PG_URI"] = uri
    env["LETTA_ENCRYPTION_KEY"] = KEY_RIGHT
    env.pop("LETTA_ENCRYPTION_KEY_FILE", None)
    outs = []
    procs = []
    for i in range(2):
        out_path = tmp_path / f"preflight-{i}.log"
        out = out_path.open("w")
        outs.append(out_path)
        # cwd = the repo root so `-m letta.main` imports THIS tree's code
        # (the venv's console script would import an installed copy)
        procs.append(subprocess.Popen([sys.executable, "-m", "letta.main", "deployment", "preflight"], stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)))

    def waited(path):
        return "waiting for the deployment advisory lock" in path.read_text()

    deadline = time.time() + 60
    try:
        while time.time() < deadline and not all(waited(path) for path in outs):
            time.sleep(0.2)
        for path in outs:
            assert waited(path), f"the process did not wait for the lock: {path.read_text()[-500:]}"
    finally:
        holder.run("SELECT pg_advisory_unlock(CAST(:k AS bigint))", k=PREFLIGHT_LOCK_KEY)
        for proc in procs:
            proc.wait(timeout=300)
    for out_path in outs:
        text = out_path.read_text()
        assert "waiting for the deployment advisory lock" in text
    assert procs[0].returncode == 0 and procs[1].returncode == 0


def test_without_a_key_preflight_skips(fresh_pg, caplog):
    uri = fresh_pg()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(settings, "encryption_key", None)
    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    monkey.undo()
    assert result.exit_code == 0
    assert "skipped" in caplog.text
    assert _table_rows(uri, "deployment_state", ["key"], order_by="key") == []


def test_no_values_reach_stdout_stderr_or_logs(fresh_pg, caplog):
    uri = fresh_pg()
    _seed(
        uri,
        [
            f"INSERT INTO agent_environment_variables (id, organization_id, agent_id, key, value, value_enc) VALUES ('aev-s', 'org-seed', 'agent-seed', 'TOKEN', 'ph', '{PLAINTEXT_VALUE}')",
        ],
    )
    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 0, (result.stdout, result.stderr)
    for output in (result.stdout, result.stderr, caplog.text):
        assert PLAINTEXT_VALUE not in output
        assert KEY_RIGHT not in output
        assert KEY_CHECK_PROBE not in output


def test_the_opt_out_on_an_encrypted_database_refuses_in_preflight(fresh_pg, caplog, monkeypatch):
    """v0.16.44: with NO key, LETTA_ALLOW_PLAINTEXT_SECRETS=true is refused
    on a database that already carries the check row — the plaintext opt-out
    cannot turn an encrypted database into a plaintext one. (This is the
    case the check exists for: with a key the run encrypts normally.)"""
    uri = fresh_pg()
    _seed(uri, [f"INSERT INTO deployment_state (key, value) VALUES ('{KEY_CHECK_STATE_KEY}', '{CryptoUtils.encrypt(KEY_CHECK_PROBE)}')"])
    monkeypatch.setattr(settings, "encryption_key", None)
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    before = _snapshot(uri)
    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 2
    assert "the plaintext opt-out cannot be used on it" in caplog.text
    assert _snapshot(uri) == before


def test_the_opt_out_with_a_key_is_ignored_with_a_warning(fresh_pg, caplog, monkeypatch):
    """With a key configured, the opt-out is meaningless: the run encrypts
    normally and logs one WARNING that the opt-out is ignored."""
    uri = fresh_pg()
    _seed(uri, [f"INSERT INTO deployment_state (key, value) VALUES ('{KEY_CHECK_STATE_KEY}', '{CryptoUtils.encrypt(KEY_CHECK_PROBE)}')"])
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    before = _snapshot(uri)
    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 0, (result.stdout, result.stderr)
    assert "the plaintext opt-out is ignored" in caplog.text
    assert _snapshot(uri) == before  # a valid check row + nothing to rewrite


def test_the_opt_out_without_a_key_or_check_row_skips(fresh_pg, caplog, monkeypatch):
    """No key + opt-out + NO check row: a plaintext deployment, nothing to
    do — the skip path."""
    uri = fresh_pg()
    monkeypatch.setattr(settings, "encryption_key", None)
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 0
    assert "skipped" in caplog.text
    assert _table_rows(uri, "deployment_state", ["key"], order_by="key") == []


async def test_the_opt_out_on_an_encrypted_database_refuses_at_startup(fresh_pg, monkeypatch):
    """The startup check refuses the same way (no key + opt-out + check row)."""
    import asyncio

    uri = fresh_pg()
    _seed(uri, [f"INSERT INTO deployment_state (key, value) VALUES ('{KEY_CHECK_STATE_KEY}', '{CryptoUtils.encrypt(KEY_CHECK_PROBE)}')"])
    from letta.security.server_credentials import check_encryption_at_startup

    monkeypatch.setattr(settings, "encryption_key", None)
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    # the check is sync (it asyncio.runs its read); this test itself runs on
    # a loop, so call it from a worker thread like the sync startup does
    with pytest.raises(RuntimeError) as excinfo:
        await asyncio.to_thread(check_encryption_at_startup, secure=True)
    assert "the plaintext opt-out cannot be used on it" in str(excinfo.value)


# ---- the read-only server-side check ----


async def test_the_lifespan_check_refuses_a_wrong_key(fresh_pg, caplog):
    uri = fresh_pg()
    monkey_wrong = pytest.MonkeyPatch()
    monkey_wrong.setattr(settings, "encryption_key", KEY_WRONG)
    wrong_value = CryptoUtils.encrypt(KEY_CHECK_PROBE)
    monkey_wrong.undo()
    _seed(uri, [f"INSERT INTO deployment_state (key, value) VALUES ('{KEY_CHECK_STATE_KEY}', '{wrong_value}')"])
    from letta.cli.deployment_cli import verify_key_check_async

    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError) as excinfo:
            await verify_key_check_async()
    assert "not the key the database was encrypted with" in str(excinfo.value)


async def test_the_lifespan_check_refuses_the_opt_out_on_an_encrypted_database(fresh_pg, monkeypatch):
    """The lifespan branch of the opt-out refusal: no key + opt-out + check
    row raises before the server becomes ready (it cannot fail open under a
    running loop — the import-time check defers to exactly this)."""
    uri = fresh_pg()
    _seed(uri, [f"INSERT INTO deployment_state (key, value) VALUES ('{KEY_CHECK_STATE_KEY}', '{CryptoUtils.encrypt(KEY_CHECK_PROBE)}')"])
    from letta.cli.deployment_cli import verify_key_check_async

    monkeypatch.setattr(settings, "encryption_key", None)
    monkeypatch.setattr(settings, "allow_plaintext_secrets", True)
    with pytest.raises(RuntimeError) as excinfo:
        await verify_key_check_async()
    assert "the plaintext opt-out cannot be used on it" in str(excinfo.value)


async def test_the_lifespan_check_only_warns_without_a_check_row(fresh_pg, caplog):
    fresh_pg()
    from letta.cli.deployment_cli import verify_key_check_async

    with caplog.at_level(logging.WARNING):
        await verify_key_check_async()  # must not raise
    assert "no encryption key check row found" in caplog.text


async def test_the_lifespan_check_passes_with_a_valid_check_row(fresh_pg, caplog):
    uri = fresh_pg()
    _seed(uri, [f"INSERT INTO deployment_state (key, value) VALUES ('{KEY_CHECK_STATE_KEY}', '{CryptoUtils.encrypt(KEY_CHECK_PROBE)}')"])
    from letta.cli.deployment_cli import verify_key_check_async

    with caplog.at_level(logging.WARNING):
        await verify_key_check_async()  # must not raise and must not warn
    assert "no encryption key check row found" not in caplog.text


# ---- SQLite: preflight skips ----


def test_on_sqlite_preflight_skips(monkeypatch, caplog):
    monkeypatch.delenv("LETTA_PG_URI", raising=False)
    from letta.main import app

    with caplog.at_level(logging.INFO):
        result = CliRunner().invoke(app, ["deployment", "preflight"])
    assert result.exit_code == 0
    assert "not a Postgres deployment" in caplog.text


# ---- static wiring ----


def test_startup_sh_runs_preflight_after_the_migration_and_before_the_collector():
    start = (ROOT / "letta" / "server" / "startup.sh").read_text()
    lines = start.splitlines()
    alembic_idx = [i for i, line in enumerate(lines) if "alembic upgrade head" in line]
    preflight_idx = [i for i, line in enumerate(lines) if "letta deployment preflight" in line and not line.strip().startswith("#")]
    collector_idx = [i for i, line in enumerate(lines) if "otelcol-contrib" in line]
    exec_idx = [i for i, line in enumerate(lines) if line.strip() == "exec $CMD"]
    assert alembic_idx and preflight_idx and collector_idx and exec_idx
    assert alembic_idx[0] < preflight_idx[0] < collector_idx[0] < exec_idx[0]
    # a non-zero exit is mapped to a message and re-raised with the same code
    assert 'exit "$preflight_rc"' in start
    for code in ("2", "3", "4"):
        assert f"{code})" in start
    # the preflight is NOT exported into the environment
    assert "export LETTA_ENCRYPTION_KEY" not in start
