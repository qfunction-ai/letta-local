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

import asyncio
import logging
import os
import pathlib
import sys
import time
from urllib.parse import urlparse

import pytest
from typer.testing import CliRunner

from letta.helpers.crypto_utils import CryptoUtils
from letta.schemas.environment_variables import SandboxEnvironmentVariableCreate
from letta.schemas.sandbox_config import LocalSandboxConfig, SandboxConfig, SandboxConfigCreate, SandboxType
from letta.services.sandbox_config_manager import SandboxConfigManager
from letta.services.user_manager import UserManager
from letta.settings import settings
from sqlalchemy import select
from letta.orm.sandbox_config import SandboxConfig as SandboxConfigModel
from tests.security.conftest import (
    AMBIGUOUS_VALUE,
    KEY_CHECK_PROBE,
    KEY_CHECK_STATE_KEY,
    KEY_RIGHT,
    KEY_WRONG,
    PLAINTEXT_VALUE,
    PREFLIGHT_LOCK_KEY,
    _pg_parts,
    _run_preflight,
    _seed,
    _snapshot,
    _table_rows,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]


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


def test_a_kept_only_database_logs_kept_and_nothing_to_rewrite(fresh_pg, caplog):
    """A legacy row whose encrypted copy was written under another key is
    kept: the preflight reports kept=1, says nothing to rewrite, and
    never claims it re-encrypted rows. The key-check row is seeded first,
    encrypted under the configured key — kept applies only after the key
    check matches; without it the marked wrong-key value reads as a bad
    key, not a bad row."""
    from tests.security.conftest import KEY_WRONG, KEY_CHECK_PROBE, KEY_CHECK_STATE_KEY, _run_preflight, _seed, _wait_for_log

    uri = fresh_pg()
    _seed(uri, [f"INSERT INTO deployment_state (key, value) VALUES ('{KEY_CHECK_STATE_KEY}', '{CryptoUtils.encrypt(KEY_CHECK_PROBE)}')"])
    wrong_key_value = CryptoUtils.encrypt("the-readable-copy", master_key=KEY_WRONG)
    _seed(
        uri,
        [
            "INSERT INTO providers (id, name, provider_type, provider_category, api_key, api_key_enc, organization_id) "
            f"VALUES ('provider-kept-01', 'kept', 'openai_compatible', 'base', 'the-readable-copy', "
            f"'{wrong_key_value}', '00000000-0000-0000-0000-000000000000')"
        ],
    )

    result = _run_preflight()
    assert result.exit_code == 0, result.output

    _wait_for_log(caplog, "kept=1")
    _wait_for_log(caplog, "deployment preflight: nothing to rewrite")
    assert not any("re-encrypted" in record.getMessage() for record in caplog.records), [
        record.getMessage() for record in caplog.records
    ]


def test_a_kept_only_database_without_a_key_check_row_exits_2(fresh_pg, caplog):
    """Without a key-check row, a marked value that does not decrypt is
    a wrong-key database, not a kept row: the probe refuses and the
    preflight exits 2 (the safe behaviour the kept test above builds
    on)."""
    from tests.security.conftest import KEY_WRONG, _run_preflight, _seed

    uri = fresh_pg()
    wrong_key_value = CryptoUtils.encrypt("the-readable-copy", master_key=KEY_WRONG)
    _seed(
        uri,
        [
            "INSERT INTO providers (id, name, provider_type, provider_category, api_key, api_key_enc, organization_id) "
            f"VALUES ('provider-kept-02', 'kept', 'openai_compatible', 'base', 'the-readable-copy', "
            f"'{wrong_key_value}', '00000000-0000-0000-0000-000000000000')"
        ],
    )

    before = _snapshot(uri)

    with caplog.at_level(logging.INFO):
        result = _run_preflight()
    assert result.exit_code == 2
    assert "not the key the database was encrypted with" in caplog.text
    assert _snapshot(uri) == before  # a refused run writes nothing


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


# ---- the sandbox config identity round trip (Blocker-5) ----
#
# SandboxConfig.to_pydantic() is the load point for stored sandbox
# configs. When it drops the row's id, the schema generates a fresh one,
# and every caller of the returned id — the startup's create-or-update,
# the sandbox env-var lookups, the REST views — addresses a row that does
# not exist: a restored .43 row (the documented dump-and-restore
# migration) crashes the server at startup, a .44 operator who changes
# the tool sandbox directory between restarts crashes it too, and
# sandbox-level environment variables are never delivered to tools on
# fresh databases. These tests pin the identity and the field round trip
# through the manager's own calls, on a fresh Postgres database each.

LEGACY_SANDBOX_ID = "sandbox-a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d"


async def _ensure_default_actor():
    from tests.security.conftest import ensure_default_actor

    return await ensure_default_actor()

async def _seed_legacy_row(organization_id: str, config: dict) -> str:
    """Insert a .43-shaped row: type local, the org, a config that differs
    from what the current boot would write."""
    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        row = SandboxConfigModel(
            id=LEGACY_SANDBOX_ID,
            type=SandboxType.LOCAL,
            organization_id=organization_id,
            config=config,
        )
        session.add(row)
        await session.commit()
    return row.id


async def _sandbox_table_rows() -> list:
    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        return list((await session.execute(select(SandboxConfigModel))).scalars().all())


def test_the_startup_update_path_addresses_the_existing_sandbox_row(fresh_pg):
    """A .43-shaped row: the startup's create-or-update must update THE
    seeded row, not die on an id the load point invented."""
    fresh_pg()

    async def run():
        actor = await _ensure_default_actor()
        seeded_id = await _seed_legacy_row(actor.organization_id, {"sandbox_dir": "/legacy/tool-exec-dir"})
        mgr = SandboxConfigManager()
        try:
            returned = await mgr.create_or_update_sandbox_config_async(
                SandboxConfigCreate(config=LocalSandboxConfig(sandbox_dir="/app/tool-exec-dir")), actor=actor
            )
        except Exception as e:
            from letta.orm.errors import NoResultFound

            if isinstance(e, NoResultFound):
                pytest.fail(
                    "the create-or-update path raised NoResultFound: the load point handed it a generated id "
                    f"instead of the stored row's ({type(e).__name__}: {e})"
                )
            raise
        return seeded_id, returned, await _sandbox_table_rows()

    seeded_id, returned, rows = asyncio.run(run())
    assert returned.id == seeded_id == LEGACY_SANDBOX_ID, (
        f"the returned id must be the stored row's ({seeded_id}), got {returned.id}"
    )
    assert len(rows) == 1, f"the update must keep one row, found {len(rows)}"
    assert rows[0].config.get("sandbox_dir") == "/app/tool-exec-dir", "the stored config must be the new one"


def test_two_sandbox_writes_to_the_same_type_keep_one_row(fresh_pg):
    fresh_pg()

    async def run():
        actor = await _ensure_default_actor()
        mgr = SandboxConfigManager()
        first = await mgr.create_or_update_sandbox_config_async(
            SandboxConfigCreate(config=LocalSandboxConfig(sandbox_dir="/tools-a")), actor=actor
        )
        second = await mgr.create_or_update_sandbox_config_async(
            SandboxConfigCreate(config=LocalSandboxConfig(sandbox_dir="/tools-b")), actor=actor
        )
        return first, second, await _sandbox_table_rows()

    first, second, rows = asyncio.run(run())
    assert second.id == first.id, f"the second write must address the first row ({first.id}), got {second.id}"
    assert len(rows) == 1, f"one row must remain, found {len(rows)}"


def test_an_unchanged_sandbox_lookup_returns_the_stored_id(fresh_pg):
    fresh_pg()

    async def run():
        actor = await _ensure_default_actor()
        mgr = SandboxConfigManager()
        stored = await mgr.create_or_update_sandbox_config_async(
            SandboxConfigCreate(config=LocalSandboxConfig(sandbox_dir="/tools-a")), actor=actor
        )
        found = await mgr.get_sandbox_config_by_type_async(SandboxType.LOCAL, actor=actor)
        return stored, found

    stored, found = asyncio.run(run())
    assert found is not None
    assert found.id == stored.id, f"the lookup must return the stored id ({stored.id}), got {found.id}"


def test_sandbox_env_vars_are_delivered_through_the_default_config_id(fresh_pg):
    fresh_pg()

    async def run():
        actor = await _ensure_default_actor()
        mgr = SandboxConfigManager()
        await mgr.create_or_update_sandbox_config_async(
            SandboxConfigCreate(config=LocalSandboxConfig(sandbox_dir="/tools-a")), actor=actor
        )
        # the env var is created on the id read from the TABLE, not on the
        # id the load point handed back — on the defect the latter is a
        # phantom that would fail here with a foreign-key error instead of
        # the assertion below
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = (await session.execute(select(SandboxConfigModel))).scalars().one()
        await mgr.create_sandbox_env_var_async(
            SandboxEnvironmentVariableCreate(key="UPG_PROBE_VAR", value="probe-value"),
            sandbox_config_id=row.id,
            actor=actor,
        )
        cfg = await mgr.get_or_create_default_sandbox_config_async(SandboxType.LOCAL, actor)
        env = await mgr.get_sandbox_env_vars_as_dict_async(sandbox_config_id=cfg.id, actor=actor)
        return cfg, env

    cfg, env = asyncio.run(run())
    assert "UPG_PROBE_VAR" in env, (
        f"the sandbox env var must be delivered through the default config's id ({cfg.id}); "
        f"the dict held {sorted(env)}"
    )


def test_the_sandbox_load_point_carries_every_orm_column(fresh_pg):
    fresh_pg()

    async def run():
        actor = await _ensure_default_actor()
        mgr = SandboxConfigManager()
        stored = await mgr.create_or_update_sandbox_config_async(
            SandboxConfigCreate(config=LocalSandboxConfig(sandbox_dir="/tools-a")), actor=actor
        )
        found = await mgr.get_sandbox_config_by_type_async(SandboxType.LOCAL, actor=actor)
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = (await session.execute(select(SandboxConfigModel))).scalars().one()
        return stored, found, row

    stored, found, row = asyncio.run(run())

    # the field list is built from the schema and the ORM columns, with the
    # creator fields mapped to their underscore-prefixed columns
    # the field list is built from the TABLE: every schema field that is
    # also a column travels (directly or through its underscore-prefixed
    # creator column); a schema field added later that is also a column is
    # picked up automatically
    cols = {c.key for c in SandboxConfigModel.__table__.columns}
    column_for = {}
    for field in SandboxConfig.model_fields:
        if field in cols:
            column_for[field] = field
        elif "_" + field in cols:
            column_for[field] = "_" + field
    assert {"id", "created_by_id", "last_updated_by_id"}.issubset(column_for), (
        "the round trip must at least cover the identity and the creator fields; "
        f"the mapping held {sorted(column_for)}"
    )
    for field, column in column_for.items():
        expected = getattr(row, column)
        actual = getattr(found, field)
        assert actual == expected, (
            f"the load point must carry {field}: the row has {expected!r}, the pydantic has {actual!r}"
        )
    assert stored.id == row.id


def test_two_concurrent_agent_creates_in_a_fresh_pg_org_stay_idempotent(fresh_pg):
    """The concurrency bound where it matters: two agent creates racing in
    the same fresh organization on Postgres both succeed — each one runs
    the self-healing repair — and the repair's Postgres upsert (a native
    on_conflict_do_update keyed on name and organization) leaves exactly
    one row per base tool."""
    fresh_pg()

    async def run():
        import uuid

        from letta.orm import Tool as ToolModel
        from letta.orm.provider import Provider as ProviderOrm
        from letta.orm.provider_model import ProviderModel as ProviderModelOrm
        from letta.schemas.agent import CreateAgent
        from letta.schemas.llm_config import LLMConfig
        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.schemas.user import User as PydanticUser
        from letta.server.db import db_registry
        from letta.services.agent_manager import AgentManager
        from letta.services.organization_manager import OrganizationManager
        from sqlalchemy import func, select

        org = await OrganizationManager().create_organization_async(
            PydanticOrganization(name="pg-race-org", privileged_tools=False)
        )
        actor = await UserManager().create_actor_async(PydanticUser(name="pg race user", organization_id=org.id))

        # the org-scoped byok provider model the creates resolve (the same
        # shape the app-organization route test seeds)
        provider_id = f"provider-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(
                ProviderOrm(
                    id=provider_id,
                    name="ollama",
                    provider_type="ollama",
                    provider_category="byok",
                    base_url="http://host.invalid/v1",
                    organization_id=org.id,
                )
            )
            session.add(
                ProviderModelOrm(
                    id=f"model-{uuid.uuid4()}",
                    provider_id=provider_id,
                    handle="ollama/nemotron-3-nano:4b",
                    display_name="nemotron-3-nano:4b",
                    name="nemotron-3-nano:4b",
                    model_type="llm",
                    model_endpoint_type="ollama",
                    max_context_window=8192,
                    supports_tool_calling=True,
                    organization_id=org.id,
                )
            )
            await session.flush()

        manager = AgentManager()

        async def create(name):
            return await manager.create_agent_async(
                agent_create=CreateAgent(
                    name=name,
                    llm_config=LLMConfig(
                        model="nemotron-3-nano:4b",
                        model_endpoint_type="ollama",
                        model_endpoint="http://host.invalid/v1",
                        provider_name="ollama",
                        context_window=8192,
                        handle="ollama/nemotron-3-nano:4b",
                    ),
                ),
                actor=actor,
            )

        first, second = await asyncio.gather(create("pg-race-a"), create("pg-race-b"))

        async with db_registry.async_session() as session:
            counts = (
                await session.execute(
                    select(ToolModel.name, func.count()).where(ToolModel.organization_id == org.id).group_by(ToolModel.name)
                )
            ).all()
        return first, second, counts

    first, second, counts = asyncio.run(run())
    assert first is not None
    assert second is not None
    assert counts, "the fresh organization carried no tools after two creates"
    duplicated = {name: count for name, count in counts if count > 1}
    assert duplicated == {}, f"base tools duplicated under concurrency: {duplicated}"


def test_twenty_concurrent_agent_create_pairs_in_fresh_pg_orgs_stay_idempotent(fresh_pg):
    """The existing pair test, run 20 times in one test: the deadlock run
    (a concurrent create deadlocked in CI) hit the race once across the suite, so one pass proves
    little — 20 fresh-organization pairs give the repair-vs-repair
    interleaving room to fire."""
    fresh_pg()

    async def run():
        import uuid

        from letta.orm import Tool as ToolModel
        from letta.orm.provider import Provider as ProviderOrm
        from letta.orm.provider_model import ProviderModel as ProviderModelOrm
        from letta.schemas.agent import CreateAgent
        from letta.schemas.llm_config import LLMConfig
        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.schemas.user import User as PydanticUser
        from letta.server.db import db_registry
        from letta.services.agent_manager import AgentManager
        from letta.services.organization_manager import OrganizationManager
        from sqlalchemy import func, select

        failures = []
        for i in range(20):
            org = await OrganizationManager().create_organization_async(
                PydanticOrganization(name=f"pg-race-20-{i}", privileged_tools=False)
            )
            actor = await UserManager().create_actor_async(PydanticUser(name=f"pg race user {i}", organization_id=org.id))

            provider_id = f"provider-{uuid.uuid4()}"
            async with db_registry.async_session() as session:
                session.add(
                    ProviderOrm(
                        id=provider_id,
                        name="ollama",
                        provider_type="ollama",
                        provider_category="byok",
                        base_url="http://host.invalid/v1",
                        organization_id=org.id,
                    )
                )
                session.add(
                    ProviderModelOrm(
                        id=f"model-{uuid.uuid4()}",
                        provider_id=provider_id,
                        handle="ollama/nemotron-3-nano:4b",
                        display_name="nemotron-3-nano:4b",
                        name="nemotron-3-nano:4b",
                        model_type="llm",
                        model_endpoint_type="ollama",
                        max_context_window=8192,
                        supports_tool_calling=True,
                        organization_id=org.id,
                    )
                )
                await session.flush()

            manager = AgentManager()

            async def create(name):
                return await manager.create_agent_async(
                    agent_create=CreateAgent(
                        name=name,
                        llm_config=LLMConfig(
                            model="nemotron-3-nano:4b",
                            model_endpoint_type="ollama",
                            model_endpoint="http://host.invalid/v1",
                            provider_name="ollama",
                            context_window=8192,
                            handle="ollama/nemotron-3-nano:4b",
                        ),
                    ),
                    actor=actor,
                )

            try:
                first, second = await asyncio.gather(create(f"pg-race-20-{i}-a"), create(f"pg-race-20-{i}-b"))
                async with db_registry.async_session() as session:
                    counts = (
                        await session.execute(
                            select(ToolModel.name, func.count())
                            .where(ToolModel.organization_id == org.id)
                            .group_by(ToolModel.name)
                        )
                    ).all()
                duplicated = {name: count for name, count in counts if count > 1}
                if first is None or second is None:
                    failures.append((i, "a create returned None"))
                if duplicated:
                    failures.append((i, f"base tools duplicated: {duplicated}"))
            except Exception as e:
                failures.append((i, f"{type(e).__name__}: {e}"))
        return failures

    failures = asyncio.run(run())
    assert failures == [], f"the 20-iteration race produced failures: {failures}"


def test_the_repair_path_never_updates_an_existing_base_tool_row(fresh_pg):
    """The repair must fill missing rows and never rewrite existing ones:
    a pre-seeded base tool keeps its updated_at and attribution after a
    repair-triggering create (the DO UPDATE refresh is startup/admin
    only)."""
    fresh_pg()

    async def run():
        import uuid

        from letta.orm import Tool as ToolModel
        from letta.orm.provider import Provider as ProviderOrm
        from letta.orm.provider_model import ProviderModel as ProviderModelOrm
        from letta.schemas.agent import CreateAgent
        from letta.schemas.llm_config import LLMConfig
        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.schemas.user import User as PydanticUser
        from letta.server.db import db_registry
        from letta.services.agent_manager import AgentManager
        from letta.services.organization_manager import OrganizationManager
        from letta.services.tool_manager import base_tool_names
        from sqlalchemy import select

        org = await OrganizationManager().create_organization_async(
            PydanticOrganization(name="pg-repair-org", privileged_tools=False)
        )
        actor = await UserManager().create_actor_async(PydanticUser(name="pg repair user", organization_id=org.id))

        provider_id = f"provider-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(
                ProviderOrm(
                    id=provider_id,
                    name="ollama",
                    provider_type="ollama",
                    provider_category="byok",
                    base_url="http://host.invalid/v1",
                    organization_id=org.id,
                )
            )
            session.add(
                ProviderModelOrm(
                    id=f"model-{uuid.uuid4()}",
                    provider_id=provider_id,
                    handle="ollama/nemotron-3-nano:4b",
                    display_name="nemotron-3-nano:4b",
                    name="nemotron-3-nano:4b",
                    model_type="llm",
                    model_endpoint_type="ollama",
                    max_context_window=8192,
                    supports_tool_calling=True,
                    organization_id=org.id,
                )
            )
            await session.flush()

        # seed ONE base tool with a distinctly old updated_at: the repair
        # must skip it (insert-only), not refresh it
        seeded_name = sorted(base_tool_names())[0]
        async with db_registry.async_session() as session:
            session.add(
                ToolModel(
                    id=f"tool-{uuid.uuid4()}",
                    name=seeded_name,
                    tags=[],
                    source_type="python",
                    tool_type="custom",
                    return_char_limit=16000,
                    description="seeded row the repair must not touch",
                    json_schema={},
                    organization_id=org.id,
                    _created_by_id=actor.id,
                    _last_updated_by_id=actor.id,
                )
            )
            await session.commit()

        async with db_registry.async_session() as session:
            seeded_before = (
                await session.execute(
                    select(ToolModel).where(ToolModel.name == seeded_name, ToolModel.organization_id == org.id)
                )
            ).scalar_one()
            before_updated_at = seeded_before.updated_at
            before_created_by = seeded_before._created_by_id

        # a create requesting a DIFFERENT missing base tool triggers the
        # repair, which upserts the whole base set — including seeded_name
        other_base = sorted(name for name in base_tool_names() if name != seeded_name)[0]
        manager = AgentManager()
        await manager.create_agent_async(
            agent_create=CreateAgent(
                name="pg-repair-agent",
                tools=[other_base],
                llm_config=LLMConfig(
                    model="nemotron-3-nano:4b",
                    model_endpoint_type="ollama",
                    model_endpoint="http://host.invalid/v1",
                    provider_name="ollama",
                    context_window=8192,
                    handle="ollama/nemotron-3-nano:4b",
                ),
            ),
            actor=actor,
        )

        async with db_registry.async_session() as session:
            seeded_after = (
                await session.execute(
                    select(ToolModel).where(ToolModel.name == seeded_name, ToolModel.organization_id == org.id)
                )
            ).scalar_one()
            after_updated_at = seeded_after.updated_at
            after_created_by = seeded_after._created_by_id
            after_description = seeded_after.description
            healed = (
                await session.execute(select(ToolModel).where(ToolModel.name == other_base, ToolModel.organization_id == org.id))
            ).scalar_one()

        return before_updated_at, after_updated_at, before_created_by, after_created_by, after_description, healed

    (
        before_updated_at,
        after_updated_at,
        before_created_by,
        after_created_by,
        after_description,
        healed,
    ) = asyncio.run(run())
    assert healed is not None, "the repair did not heal the missing base tool"
    assert before_updated_at == after_updated_at, (
        f"the repair rewrote the existing base tool's updated_at ({before_updated_at} -> {after_updated_at})"
    )
    assert before_created_by == after_created_by, "the repair rewrote the existing base tool's attribution"
    assert after_description == "seeded row the repair must not touch", (
        f"the repair rewrote the existing base tool's description: {after_description!r}"
    )


def test_the_list_tools_repair_never_updates_an_existing_base_tool_row(fresh_pg):
    """Same rule for list_tools_async's lazy repair: listing with base
    tools missing fills the missing rows and never rewrites an existing
    base tool's updated_at or attribution."""
    fresh_pg()

    async def run():
        import uuid

        from letta.orm import Tool as ToolModel
        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.schemas.user import User as PydanticUser
        from letta.server.db import db_registry
        from letta.services.organization_manager import OrganizationManager
        from letta.services.tool_manager import base_tool_names
        from letta.services.user_manager import UserManager
        from sqlalchemy import select

        org = await OrganizationManager().create_organization_async(
            PydanticOrganization(name="pg-list-repair-org", privileged_tools=False)
        )
        actor = await UserManager().create_actor_async(PydanticUser(name="pg list repair user", organization_id=org.id))

        seeded_name = sorted(base_tool_names())[0]
        async with db_registry.async_session() as session:
            session.add(
                ToolModel(
                    id=f"tool-{uuid.uuid4()}",
                    name=seeded_name,
                    tags=[],
                    source_type="python",
                    tool_type="custom",
                    return_char_limit=16000,
                    description="seeded row the list repair must not touch",
                    json_schema={},
                    organization_id=org.id,
                    _created_by_id=actor.id,
                    _last_updated_by_id=actor.id,
                )
            )
            await session.commit()

        async with db_registry.async_session() as session:
            seeded_before = (
                await session.execute(
                    select(ToolModel).where(ToolModel.name == seeded_name, ToolModel.organization_id == org.id)
                )
            ).scalar_one()
            before_updated_at = seeded_before.updated_at
            before_created_by = seeded_before._created_by_id

        other_base = sorted(name for name in base_tool_names() if name != seeded_name)[0]
        from letta.services.tool_manager import ToolManager

        # the list with the repair on: one seeded tool exists, everything
        # else (other_base included) is missing
        await ToolManager().list_tools_async(actor=actor)

        async with db_registry.async_session() as session:
            seeded_after = (
                await session.execute(
                    select(ToolModel).where(ToolModel.name == seeded_name, ToolModel.organization_id == org.id)
                )
            ).scalar_one()
            after_updated_at = seeded_after.updated_at
            after_created_by = seeded_after._created_by_id
            after_description = seeded_after.description
            healed = (
                await session.execute(select(ToolModel).where(ToolModel.name == other_base, ToolModel.organization_id == org.id))
            ).scalar_one()

        return before_updated_at, after_updated_at, before_created_by, after_created_by, after_description, healed

    (
        before_updated_at,
        after_updated_at,
        before_created_by,
        after_created_by,
        after_description,
        healed,
    ) = asyncio.run(run())
    assert healed is not None, "the list repair did not heal the missing base tool"
    assert before_updated_at == after_updated_at, (
        f"the list repair rewrote the existing base tool's updated_at ({before_updated_at} -> {after_updated_at})"
    )
    assert before_created_by == after_created_by, "the list repair rewrote the existing base tool's attribution"
    assert after_description == "seeded row the list repair must not touch", (
        f"the list repair rewrote the existing base tool's description: {after_description!r}"
    )
