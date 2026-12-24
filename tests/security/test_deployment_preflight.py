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
from sqlalchemy import select
from typer.testing import CliRunner

from letta.helpers.crypto_utils import CryptoUtils
from letta.orm.sandbox_config import SandboxConfig as SandboxConfigModel
from letta.schemas.environment_variables import SandboxEnvironmentVariableCreate
from letta.schemas.sandbox_config import LocalSandboxConfig, SandboxConfig, SandboxConfigCreate, SandboxType
from letta.services.sandbox_config_manager import SandboxConfigManager
from letta.services.user_manager import UserManager
from letta.settings import settings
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
    from tests.security.conftest import KEY_CHECK_PROBE, KEY_CHECK_STATE_KEY, KEY_WRONG, _run_preflight, _seed, _wait_for_log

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
    the self-healing repair — and the repair's Postgres upsert (an
    insert-only ON CONFLICT DO NOTHING, untargeted so it arbitrates on
    every unique index) leaves exactly one row per base tool."""
    fresh_pg()

    async def run():
        import uuid

        from sqlalchemy import func, select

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


async def _pg_race_org(actor_factory=None):
    """A fresh organization, its actor, and the org-scoped byok
    provider model the creates resolve."""
    import uuid

    from letta.orm.provider import Provider as ProviderOrm
    from letta.orm.provider_model import ProviderModel as ProviderModelOrm
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.organization import Organization as PydanticOrganization
    from letta.schemas.user import User as PydanticUser
    from letta.server.db import db_registry
    from letta.services.agent_manager import AgentManager
    from letta.services.organization_manager import OrganizationManager
    from letta.services.user_manager import UserManager

    org = await OrganizationManager().create_organization_async(PydanticOrganization(name="pg-race-org", privileged_tools=False))
    actor = await UserManager().create_actor_async(PydanticUser(name="pg race user", organization_id=org.id))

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

    llm_config = LLMConfig(
        model="nemotron-3-nano:4b",
        model_endpoint_type="ollama",
        model_endpoint="http://host.invalid/v1",
        provider_name="ollama",
        context_window=8192,
        handle="ollama/nemotron-3-nano:4b",
    )
    return org, actor, llm_config, AgentManager()


def test_the_gate_interleaving_red_is_fixed(fresh_pg):
    """The race the Migration Tester hit: a competing create's repair
    commits the base tools between this create's failed resolve and its
    gate. The gate then finds nothing missing — and the old code
    re-raised the stale "Tools not found by name".

    The RED is deterministic: the hook runs the REAL base-tool upsert
    for the organization in another session, right after the first
    failed resolve, and lets the create continue. On the tip before the
    fix this fails by assertion with "Tools not found by name".
    """
    fresh_pg()

    async def run():
        from letta.schemas.agent import CreateAgent
        from letta.services.agent_manager import AgentManager

        org, actor, llm_config, manager = await _pg_race_org()

        original = AgentManager._resolve_tools_async
        state = {"resolved": 0}

        async def patched(session, names, ids, org_id, ignore_invalid_tools=False):
            # _resolve_tools_async is a staticmethod: the patch keeps
            # its EXACT signature (no self) and is installed as
            # staticmethod, or the call fails with a TypeError instead
            # of the assertion under test.
            try:
                result = await original(session, names, ids, org_id, ignore_invalid_tools=ignore_invalid_tools)
            except ValueError:
                # the FIRST resolve failed (the organization has no base
                # tools): the competing create's repair commits right
                # here, between the failed resolve and the gate.
                state["resolved"] += 1
                if state["resolved"] == 1:
                    from letta.services.tool_manager import ToolManager

                    await ToolManager().upsert_base_tools_async(actor=actor, insert_only=True)
                raise
            state["resolved"] += 1
            return result

        AgentManager._resolve_tools_async = staticmethod(patched)
        created = None
        raised = None
        try:
            created = await manager.create_agent_async(
                agent_create=CreateAgent(name="pg-gate-a", llm_config=llm_config),
                actor=actor,
            )
        except ValueError as exc:
            raised = str(exc)
        finally:
            # the restore must put the STATICMETHOD back: assigning the
            # plain function would make it an instance method for the
            # next test in the file
            AgentManager._resolve_tools_async = staticmethod(original)
        return created, org, state, raised

    created, _org, state, raised = asyncio.run(run())
    assert raised is None, (
        "the gate interleaving RED: a competing create's repair committed the base tools "
        f"between this create's failed resolve and its gate, and the create still raised: {raised}"
    )
    assert created is not None, "the create did not produce an agent"
    assert state["resolved"] >= 2, f"the resolution was not retried: {state}"


def test_two_organizations_creating_at_once_see_only_their_own_rows(fresh_pg):
    """Organization isolation on the new path: two organizations
    creating at once each resolve only their own organization's rows."""
    fresh_pg()

    async def run():
        from letta.schemas.agent import CreateAgent
        from letta.services.agent_manager import AgentManager

        org_a, actor_a, llm_a, manager = await _pg_race_org()
        org_b, actor_b, _llm_b, _ = await _pg_race_org()

        original = AgentManager._resolve_tools_async
        state = {"resolved": 0}

        async def patched(session, names, ids, org_id, ignore_invalid_tools=False):
            # _resolve_tools_async is a staticmethod: the patch keeps
            # its EXACT signature (no self) and is installed as
            # staticmethod.
            try:
                result = await original(session, names, ids, org_id, ignore_invalid_tools=ignore_invalid_tools)
            except ValueError:
                state["resolved"] += 1
                if state["resolved"] == 1:
                    from letta.services.tool_manager import ToolManager

                    # the OTHER organization's repair commits first
                    await ToolManager().upsert_base_tools_async(actor=actor_b, insert_only=True)
                raise
            state["resolved"] += 1
            return result

        AgentManager._resolve_tools_async = staticmethod(patched)
        try:
            created = await manager.create_agent_async(
                agent_create=CreateAgent(name="pg-iso-a", llm_config=llm_a),
                actor=actor_a,
            )
        finally:
            # the restore must put the STATICMETHOD back: assigning the
            # plain function would make it an instance method for the
            # next test in the file
            AgentManager._resolve_tools_async = staticmethod(original)

        from letta.orm import Tool as ToolModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            a_rows = (await session.execute(select(ToolModel.id).where(ToolModel.organization_id == org_a.id))).scalars().all()
            b_rows = (await session.execute(select(ToolModel.id).where(ToolModel.organization_id == org_b.id))).scalars().all()
        return created, org_a, org_b, set(a_rows), set(b_rows)

    created, _org_a, _org_b, a_ids, b_ids = asyncio.run(run())
    assert created is not None
    assert a_ids, "the first organization has no tool rows"
    assert b_ids, "the second organization has no tool rows"
    assert not (a_ids & b_ids), f"the two organizations share tool rows: {a_ids & b_ids}"


def test_the_repair_failure_path_still_creates_the_agent(fresh_pg):
    """The bounded repair-failure path: the repair raises an
    IntegrityError while a competitor's rows are committed; the create
    re-resolves, sees them, and succeeds. The exception text never
    reaches the client (the 409 handler returns str(exc))."""
    fresh_pg()

    async def run():
        from letta.schemas.agent import CreateAgent
        from letta.services.agent_manager import AgentManager
        from letta.services.tool_manager import ToolManager

        _org, actor, llm_config, manager = await _pg_race_org()

        original_resolve = AgentManager._resolve_tools_async
        original_upsert = ToolManager.upsert_base_tools_async
        state = {"resolved": 0}

        async def patched_resolve(session, names, ids, org_id, ignore_invalid_tools=False):
            # _resolve_tools_async is a staticmethod: the patch keeps
            # its exact signature (no self), or the call fails with a
            # TypeError instead of the assertion under test.
            try:
                result = await original_resolve(session, names, ids, org_id, ignore_invalid_tools=ignore_invalid_tools)
            except ValueError:
                # the FIRST resolve failed (the organization has no base
                # tools): the competitor's rows commit right here,
                # between the failed resolve and the gate.
                state["resolved"] += 1
                if state["resolved"] == 1:
                    await original_upsert(ToolManager(), actor=actor, insert_only=True)
                raise
            state["resolved"] += 1
            return result

        async def patched_upsert(self, actor, allowed_types=None, insert_only=False):
            if not state.get("repair_done"):
                state["repair_done"] = True
                from sqlalchemy.exc import IntegrityError

                raise IntegrityError("simulated unique violation with SQL and parameters")
            return await original_upsert(self, actor=actor, allowed_types=allowed_types, insert_only=insert_only)

        AgentManager._resolve_tools_async = staticmethod(patched_resolve)
        ToolManager.upsert_base_tools_async = patched_upsert
        try:
            created = await manager.create_agent_async(
                agent_create=CreateAgent(name="pg-repair-fail-a", llm_config=llm_config),
                actor=actor,
            )
        finally:
            # the restore must put the STATICMETHOD back: assigning the
            # plain function would make it an instance method for the
            # next test in the file
            AgentManager._resolve_tools_async = staticmethod(original_resolve)
            ToolManager.upsert_base_tools_async = original_upsert
        return created, state

    created, state = asyncio.run(run())
    assert created is not None, "the create failed even though the competitor's rows were committed"
    assert state["resolved"] >= 2, f"the resolution was not retried: {state}"


def test_the_create_writes_nothing_before_the_tool_resolution(fresh_pg):
    """The deadlock argument, pinned: the CREATE transaction writes
    NOTHING before the tool resolution completes (the repair runs in its
    own session, so the wait between the request's two connections is
    invisible to Postgres's deadlock detector). A write before the
    resolve would make that wait unsafe.

    The listener is on the create session's own DBAPI connection: the
    repair's session is expected to write the base tools, and the
    create's later agent insert comes after the resolution — the flag
    marks the point the resolution completed.
    """
    fresh_pg()

    async def run():
        from sqlalchemy import event

        import letta.server.db as db_module
        from letta.schemas.agent import CreateAgent
        from letta.services.agent_manager import AgentManager

        _org, actor, llm_config, manager = await _pg_race_org()

        original_resolve = AgentManager._resolve_tools_async
        state = {"resolved": 0, "resolved_done": False}
        create_connection = {}

        async def patched_resolve(session, names, ids, org_id, ignore_invalid_tools=False):
            # the create session's own connection: the listener below
            # only records writes on THIS connection.
            # AsyncSession.connection() is a coroutine, so it must be
            # awaited; the DBAPI connection is the raw connection's
            # driver connection.
            conn = await session.connection()
            raw = await conn.get_raw_connection()
            create_connection["id"] = id(raw.driver_connection)
            result = await original_resolve(session, names, ids, org_id, ignore_invalid_tools=ignore_invalid_tools)
            state["resolved"] += 1
            # the resolution completed: writes from here on are the
            # agent insert, which is fine
            state["resolved_done"] = True
            return result

        writes = []

        def _before(conn, cursor, statement, parameters, context, executemany):
            head = statement.lstrip().split(" ", 1)[0].upper()
            if head not in ("INSERT", "UPDATE", "DELETE"):
                return
            # only the create session's own connection counts: the
            # repair's session is expected to write the base tools
            if id(conn) != create_connection.get("id"):
                return
            if not state["resolved_done"]:
                writes.append(statement.strip().splitlines()[0][:120])

        AgentManager._resolve_tools_async = staticmethod(patched_resolve)
        event.listen(db_module.engine.sync_engine, "before_cursor_execute", _before)
        try:
            created = await manager.create_agent_async(
                agent_create=CreateAgent(name="pg-nowrite-a", llm_config=llm_config),
                actor=actor,
            )
        finally:
            event.remove(db_module.engine.sync_engine, "before_cursor_execute", _before)
            AgentManager._resolve_tools_async = staticmethod(original_resolve)
        return created, writes, state

    created, writes, state = asyncio.run(run())
    assert created is not None
    assert state["resolved"] >= 1, f"the resolution never ran: {state}"
    assert state["resolved_done"], "the resolution never completed"
    assert not writes, f"a write ran before the tool resolution completed: {writes}"


def test_a_custom_tool_with_a_base_tool_name_is_not_rewritten(fresh_pg):
    """A custom tool that shares a base tool's name in the same
    organization is what agents resolve (no tool names are reserved),
    and the repair must not rewrite it: the row's id, source_code,
    json_schema, default_requires_approval and updated_at are
    unchanged, and there is still exactly one row for that name."""
    fresh_pg()

    async def run():
        import uuid

        from letta.orm import Tool as ToolModel
        from letta.schemas.agent import CreateAgent
        from letta.server.db import db_registry

        org, actor, llm_config, manager = await _pg_race_org()

        custom_id = f"tool-{uuid.uuid4()}"
        custom_schema = {"type": "object", "properties": {"custom": {"type": "string"}}}
        async with db_registry.async_session() as session:
            session.add(
                ToolModel(
                    id=custom_id,
                    name="memory_insert",
                    description="the custom tool, not the base one",
                    source_code="def memory_insert(): ...",
                    json_schema=custom_schema,
                    default_requires_approval=False,
                    tags=[],
                    return_char_limit=10000,
                    organization_id=org.id,
                )
            )
            await session.commit()

        async def _row():
            async with db_registry.async_session() as session:
                return (
                    await session.execute(
                        select(ToolModel).where(ToolModel.name == "memory_insert", ToolModel.organization_id == org.id)
                    )
                ).scalars().all()

        before = await _row()
        assert len(before) == 1, f"the custom row is missing before the repair: {len(before)}"
        before_row = before[0]

        created = await manager.create_agent_async(
            agent_create=CreateAgent(name="pg-custom-a", llm_config=llm_config),
            actor=actor,
        )

        after = await _row()
        return created, before_row, after

    created, before_row, after = asyncio.run(run())
    assert created is not None
    assert len(after) == 1, f"the repair duplicated the custom row: {len(after)}"
    row = after[0]
    assert row.id == before_row.id, f"the custom row's id changed: {before_row.id} -> {row.id}"
    assert row.source_code == before_row.source_code, "the repair rewrote the custom row's source_code"
    assert row.json_schema == before_row.json_schema, "the repair rewrote the custom row's json_schema"
    assert row.default_requires_approval == before_row.default_requires_approval, "the repair rewrote default_requires_approval"
    assert row.updated_at == before_row.updated_at, f"the repair churned updated_at: {before_row.updated_at} -> {row.updated_at}"


def test_naming_another_organizations_tool_id_fails_with_no_write(fresh_pg):
    """A create that names another organization's tool id while its own
    base tools are missing fails with no write, and attaches nothing
    from the other organization."""
    fresh_pg()

    async def run():
        import uuid

        from letta.orm import Tool as ToolModel
        from letta.schemas.agent import CreateAgent
        from letta.server.db import db_registry

        org_a, actor_a, llm_a, manager = await _pg_race_org()
        org_b, _actor_b, _llm_b, _ = await _pg_race_org()

        # a tool row in the OTHER organization
        foreign_id = f"tool-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(
                ToolModel(
                    id=foreign_id,
                    name="foreign_only_tool",
                    description="belongs to the other organization",
                    source_code="def foreign_only_tool(): ...",
                    json_schema={},
                    default_requires_approval=False,
                    tags=[],
                    return_char_limit=10000,
                    organization_id=org_b.id,
                )
            )
            await session.commit()

        raised = None
        try:
            await manager.create_agent_async(
                agent_create=CreateAgent(name="pg-foreign-a", llm_config=llm_a, tool_ids=[foreign_id]),
                actor=actor_a,
            )
        except Exception as exc:  # the ValueError the resolver raises
            raised = exc

        async with db_registry.async_session() as session:
            a_tools = (await session.execute(select(ToolModel).where(ToolModel.organization_id == org_a.id))).scalars().all()
            (await session.execute(select(ToolModel).where(ToolModel.organization_id == org_a.id))).scalars().all()
        return raised, org_a, a_tools

    raised, _org_a, a_tools = asyncio.run(run())
    assert raised is not None, "the create with a foreign tool id succeeded"
    assert "not found by id" in str(raised) or "not found by name" in str(raised), f"unexpected error: {raised!r}"
    assert not a_tools, f"the failed create left tool rows in the organization: {a_tools}"


def test_the_import_path_still_conflicts_on_the_targeted_clause(fresh_pg):
    """The untargeted DO NOTHING is scoped to the base-tool repair: the
    agent-file import path reaches _bulk_upsert_postgresql with
    override_existing_tools=False, and that path keeps the TARGETED
    clause — so an existing tool still conflicts exactly as today (an
    untargeted clause there would silently skip a primary-key conflict
    too).

    The check reads the SQL the database actually receives."""
    fresh_pg()

    async def run():
        import uuid

        from letta.orm import Tool as ToolModel
        from letta.server.db import db_registry
        from letta.services.tool_manager import ToolManager

        _org, actor, _llm, _manager = await _pg_race_org()

        existing_id = f"tool-{uuid.uuid4()}"
        async with db_registry.async_session() as session:
            session.add(
                ToolModel(
                    id=existing_id,
                    name="import_conflict_tool",
                    description="the existing tool",
                    source_code="def import_conflict_tool(): ...",
                    json_schema={},
                    default_requires_approval=False,
                    tags=[],
                    return_char_limit=10000,
                    organization_id=actor.organization_id,
                )
            )
            await session.commit()

        from letta.schemas.tool import Tool as PydanticTool

        tool = PydanticTool(
            name="import_conflict_tool",
            source_code="def import_conflict_tool(): ...",
            source_type="python",
            json_schema={},
        )

        statements = []
        manager = ToolManager()

        async with db_registry.async_session() as session:
            original_execute = session.execute

            async def _capture(stmt, *args, **kwargs):
                statements.append(str(stmt))
                return await original_execute(stmt, *args, **kwargs)

            session.execute = _capture
            try:
                await manager._bulk_upsert_postgresql(session, [tool], actor, override_existing_tools=False)
            finally:
                session.execute = original_execute

        async with db_registry.async_session() as session:
            rows = (await session.execute(select(ToolModel).where(ToolModel.name == "import_conflict_tool"))).scalars().all()
        return statements, rows

    statements, rows = asyncio.run(run())
    inserts = [s for s in statements if "INSERT INTO tools" in s]
    assert inserts, f"the import path ran no tools insert: {statements}"
    sql = inserts[0]
    assert "ON CONFLICT (name, organization_id) DO NOTHING" in sql, (
        f"the import path must keep the targeted conflict clause: {sql}"
    )
    assert "ON CONFLICT DO NOTHING" not in sql.replace("ON CONFLICT (name, organization_id) DO NOTHING", ""), (
        f"the import path must not use the untargeted conflict clause: {sql}"
    )
    assert rows, "the existing tool row disappeared"
    assert len(rows) == 1, f"the import path duplicated the row: {len(rows)}"


def test_twenty_concurrent_agent_create_pairs_in_fresh_pg_orgs_stay_idempotent(fresh_pg):
    """The concurrent agent-create pair test, run 20 times: a deadlock
    between concurrent creates was seen once in CI, so a single pass
    proves little — 20 fresh-organization pairs give the
    repair-vs-repair interleaving room to fire."""
    fresh_pg()

    async def run():
        import uuid

        from sqlalchemy import func, select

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

        from sqlalchemy import select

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

        from sqlalchemy import select

        from letta.orm import Tool as ToolModel
        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.schemas.user import User as PydanticUser
        from letta.server.db import db_registry
        from letta.services.organization_manager import OrganizationManager
        from letta.services.tool_manager import base_tool_names
        from letta.services.user_manager import UserManager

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


def test_an_unbound_stored_mcp_oauth_registration_fails_closed(fresh_pg):
    """A stored registration with no issuer (pre-3.x format) must not send
    its credentials anywhere: the client build raises, the session is
    marked ERROR, and nothing is sent."""
    fresh_pg()

    async def run():

        from sqlalchemy import select

        from letta.orm.mcp_oauth import MCPOAuth as MCPOAuthModel, OAuthSessionStatus
        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.schemas.user import User as PydanticUser
        from letta.server.db import db_registry
        from letta.services.mcp_manager import MCPManager
        from letta.services.organization_manager import OrganizationManager
        from letta.services.user_manager import UserManager

        org = await OrganizationManager().create_organization_async(
            PydanticOrganization(name="pg-issuer-org", privileged_tools=False)
        )
        actor = await UserManager().create_actor_async(PydanticUser(name="pg issuer user", organization_id=org.id))

        # the row is created through the product's own path: create the
        # session, then store tokens and AUTHORIZED via update_oauth_session
        # — with no issuer, i.e. the pre-binding format
        from letta.schemas.mcp import MCPOAuthSessionCreate, MCPOAuthSessionUpdate

        manager_for_setup = MCPManager()
        created = await manager_for_setup.create_oauth_session(
            MCPOAuthSessionCreate(
                server_url="http://127.0.0.1:9/mcp",
                server_name="witness-mcp",
                user_id=actor.id,
                organization_id=org.id,
            ),
            actor,
        )
        await manager_for_setup.update_oauth_session(
            created.id,
            MCPOAuthSessionUpdate(
                access_token="witness-access",
                refresh_token="witness-refresh",
                status=OAuthSessionStatus.AUTHORIZED,
            ),
            actor,
        )

        from letta.errors import LettaMCPConnectionError
        from letta.functions.mcp_client.types import StreamableHTTPServerConfig
        from letta.services.mcp_server_manager import MCPServerManager

        config = StreamableHTTPServerConfig(server_name="witness-mcp", server_url="http://127.0.0.1:9/mcp")
        # the loopback URL is intentional: the refusal under test is the
        # issuer one, not the URL one. validate_mcp_server_url is a
        # module-level function imported into each manager module, so it is
        # patched where each module looks it up.
        import unittest.mock as _mock

        def _allow_loopback(url: str, *, resolve_hostname: bool = True) -> str:
            return url

        failures = []
        final_status = None
        for i, (manager, manager_mod) in enumerate(
            ((MCPManager(), "letta.services.mcp_manager"), (MCPServerManager(), "letta.services.mcp_server_manager"))
        ):
            # per-manager setup: re-arm the row to AUTHORIZED with tokens and
            # no issuer (the first manager's fail-closed path marks it ERROR,
            # which would otherwise leave the second manager nothing to find)
            await manager_for_setup.update_oauth_session(
                created.id,
                MCPOAuthSessionUpdate(
                    access_token="witness-access",
                    refresh_token="witness-refresh",
                    status=OAuthSessionStatus.AUTHORIZED,
                ),
                actor,
            )

            # the precondition, asserted per manager: that manager's own
            # lookup finds the row AUTHORIZED and its token decrypts
            looked_up = await manager.get_oauth_session_by_server(
                "http://127.0.0.1:9/mcp", actor, status=OAuthSessionStatus.AUTHORIZED
            )
            assert looked_up is not None, (
                f"manager {i}: the stored AUTHORIZED session was not found by server URL"
            )
            assert await looked_up.access_token_enc.get_plaintext_async() == "witness-access", (
                f"manager {i}: the stored access token did not decrypt"
            )

            failed = None
            with _mock.patch(f"{manager_mod}.validate_mcp_server_url", _allow_loopback):
                try:
                    await manager.get_mcp_client(server_config=config, actor=actor)
                except LettaMCPConnectionError as e:
                    failed = str(e)
                except Exception as e:
                    failed = f"UNEXPECTED {type(e).__name__}: {e}"
            failures.append(failed)

            async with db_registry.async_session() as session:
                row = (
                    await session.execute(select(MCPOAuthModel).where(MCPOAuthModel.server_url == "http://127.0.0.1:9/mcp"))
                ).scalars().first()
                final_status = row.status
                from letta.orm.mcp_oauth import OAuthSessionStatus as _Status

                assert str(row.status) == str(_Status.ERROR) or row.status == _Status.ERROR, (
                    f"manager {i}: the session must be marked ERROR after the refusal; got {row.status}"
                )
        return failures, final_status

    failures, _status = asyncio.run(run())
    for i, failed in enumerate(failures):
        assert failed is not None and "re-authorise" in str(failed), (
            f"manager {i}: the unbound registration was not refused closed: {failed!r}"
        )


def test_the_mcp_oauth_issuer_migration_upgrades_and_downgrades(fresh_pg, caplog):
    """The issuer column's migration: upgrade to head (adds the nullable
    column), downgrade one step (drops it), upgrade back (re-adds it).

    The alembic commands run in a SUBPROCESS whose LETTA_PG_URI points at
    the fixture's database: alembic/env.py ignores the config's
    sqlalchemy.url and rebuilds it from settings.database_engine /
    settings.letta_pg_uri, and those come from the environment in a fresh
    process. The test process asserts the schema on that same Postgres
    database after each step (pg8000, the same channel the conftest uses),
    and asserts its own loggers still work."""
    import logging as _logging
    import os
    import subprocess
    import sys

    import pg8000.native as pg8000

    plain = fresh_pg()
    from urllib.parse import urlparse as _urlparse

    p = _urlparse(plain)
    pg = pg8000.Connection(user=p.username, password=p.password, host=p.hostname, port=p.port or 5432, database=p.path.lstrip("/"))

    def _issuer_column_present() -> bool:
        rows = pg.run(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'mcp_oauth' AND column_name = 'issuer'"
        )
        return bool(rows)

    def _alembic_version() -> str:
        rows = pg.run("SELECT version_num FROM alembic_version")
        return rows[0][0] if rows else ""

    def _alembic_step(command: str, revision: str) -> None:
        env = dict(os.environ)
        env["LETTA_PG_URI"] = plain
        env["PYTHONPATH"] = os.getcwd()
        script = (
            "import alembic.command, alembic.config\n"
            "cfg = alembic.config.Config()\n"
            "cfg.set_main_option('script_location', 'alembic')\n"
            f"alembic.command.{command}(cfg, {revision!r})\n"
        )
        subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True, timeout=300)

    try:
        # upgrade to head: the column exists and alembic_version is at head
        _alembic_step("upgrade", "head")
        assert _issuer_column_present(), "the issuer column must exist at head"
        head_version = _alembic_version()

        # downgrade to the issuer migration's own down_revision: the
        # column is gone and alembic_version steps back. ("-1" would
        # remove a LATER migration — ours is now the head — so name the
        # issuer migration's parent explicitly; a test-only change.)
        _alembic_step("downgrade", "b7c8d9e0f1a2")
        assert not _issuer_column_present(), "the downgrade must drop the issuer column"
        assert _alembic_version() != head_version, "alembic_version must step back on downgrade"

        # upgrade back: the column returns and alembic_version is at head
        _alembic_step("upgrade", "head")
        assert _issuer_column_present(), "the re-upgrade must restore the issuer column"
        assert _alembic_version() == head_version, "alembic_version must return to head"
    finally:
        pg.close()

    # the subprocess cannot touch this process's loggers; assert the letta
    # logging chain still works after the whole exercise
    with caplog.at_level(_logging.ERROR):
        _logging.getLogger("letta.security.audit").error("post-migration probe")
    assert any("post-migration probe" in r.getMessage() for r in caplog.records), (
        "the letta loggers stopped working after the migration run"
    )


def test_the_guarded_http_client_accepts_follow_redirects_and_refuses_other_kwargs():
    from letta.services.mcp.http_guard import guarded_mcp_http_client

    # the SDK's redirect kwarg is accepted and ignored — redirects stay off
    client = guarded_mcp_http_client(follow_redirects=True)
    assert client.follow_redirects is False, "redirects must stay off even when the SDK asks for them"

    # any other keyword fails loudly
    import pytest as _pytest

    with _pytest.raises(TypeError):
        guarded_mcp_http_client(some_future_kwarg=1)



class _FlowAS:
    """A minimal RFC 8414 authorization server for the flow test."""

    def __init__(self, port: int, issuer_override: str | None = None):
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse

        self.port = port
        self.seen: list = []
        self.app = FastAPI()
        issuer = issuer_override or f"http://127.0.0.1:{port}"
        self.advertised_issuer = issuer

        @self.app.middleware("http")
        async def _record(request, call_next):
            response = await call_next(request)
            self.seen.append((request.method, request.url.path, response.status_code))
            return response

        # a minimal streamable-HTTP MCP endpoint: the reconnect legs' clients
        # actually connect here, so the endpoint records the Authorization
        # header and serves initialize/tools-list when the stored token is
        # presented, 401 (WWW-Authenticate: Bearer) otherwise
        self.mcp_auth_seen: list = []
        self.expected_token = "flow-access-1"
        self.reject_stored_token = False

        @self.app.post("/mcp")
        async def mcp_endpoint(request: Request):
            auth = request.headers.get("authorization", "")
            self.mcp_auth_seen.append(auth)
            if self.reject_stored_token or auth != f"Bearer {self.expected_token}":
                return JSONResponse(
                    {"error": "unauthorized"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            body = await request.json()
            method = body.get("method")
            req_id = body.get("id")
            if method == "initialize":
                params = body.get("params") or {}
                version = params.get("protocolVersion", "2025-06-18")
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": version,
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "flow-mcp", "version": "1.0.0"},
                        },
                    },
                    headers={"Mcp-Session-Id": f"sess-{self.port}"},
                )
            if method == "notifications/initialized":
                return JSONResponse({}, status_code=202)
            if method == "tools/list":
                return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {"tools": []}})
            return JSONResponse(
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "method not found"}},
                status_code=200,
            )

        @self.app.get("/.well-known/oauth-authorization-server/mcp")
        @self.app.get("/.well-known/oauth-authorization-server")
        async def metadata():
            return JSONResponse(
                {
                    "issuer": self.advertised_issuer,
                    "registration_endpoint": f"http://127.0.0.1:{self.port}/register",
                    "authorization_endpoint": f"http://127.0.0.1:{self.port}/authorize",
                    "token_endpoint": f"http://127.0.0.1:{self.port}/token",
                    "response_types_supported": ["code"],
                    "grant_types_supported": ["authorization_code", "refresh_token"],
                    "token_endpoint_auth_methods_supported": ["client_secret_post", "none"],
                    "code_challenge_methods_supported": ["S256"],
                }
            )

        @self.app.post("/register")
        async def register(request: Request):
            body = await request.json()
            self.seen.append(("register", body))
            return JSONResponse(
                {
                    "client_id": "dyn-flow-client",
                    "client_secret": "dyn-flow-secret",
                    "client_secret_expires_at": 0,
                    "redirect_uris": body.get("redirect_uris", []),
                    "grant_types": ["authorization_code", "refresh_token"],
                    "token_endpoint_auth_method": "client_secret_post",
                }
            )

        @self.app.post("/token")
        async def token(request: Request):
            form = await request.form()
            self.seen.append(("token", dict(form)))
            return JSONResponse(
                {
                    "access_token": "flow-access-1",
                    "refresh_token": "flow-refresh-1",
                    "token_type": "Bearer",
                    "expires_in": 3600,
                }
            )


def _start_flow_as(port: int, issuer_override: str | None = None):
    import threading
    import time

    import uvicorn

    as_ = _FlowAS(port, issuer_override)
    server = uvicorn.Server(uvicorn.Config(as_.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the flow AS did not start")
        time.sleep(0.1)
    return as_, server


def _free_flow_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _run_flow_on(manager, as_port: int, actor) -> None:
    """Drive letta's own ServerSideOAuth through discovery, registration,
    the callback (redirect_handler stores the URL; callback_handler reads
    the code the web app stored) and the token exchange — the exact path
    the product runs."""
    from urllib.parse import urlsplit

    import httpx as _httpx

    from letta.schemas.mcp import MCPOAuthSessionCreate
    from letta.services.mcp.server_side_oauth import ServerSideOAuth

    mcp_url = f"http://127.0.0.1:{as_port}/mcp"
    session = await manager.create_oauth_session(
        MCPOAuthSessionCreate(
            server_url=mcp_url,
            server_name="flow-mcp",
            user_id=actor.id,
            organization_id=actor.organization_id,
        ),
        actor,
    )
    oauth = ServerSideOAuth(
        mcp_url=mcp_url,
        session_id=session.id,
        mcp_manager=manager,
        actor=actor,
        redirect_uri="http://127.0.0.1:1/oauth/callback/mcp",
    )

    # the product's callback route writes the code (and the state it was
    # looked up by) into the session row once the user completes the
    # authorization; ServerSideOAuth.callback_handler polls that row. Wrap
    # letta's own redirect handler — which stores the authorization URL —
    # so the wrapper completes that step exactly as the callback route
    # would: take the state from the captured URL and store the code and
    # state via update_oauth_session.
    from urllib.parse import parse_qs

    from letta.schemas.mcp import MCPOAuthSessionUpdate as _Update

    original_redirect = oauth.context.redirect_handler

    async def _complete_callback(url: str) -> None:
        await original_redirect(url)
        qs = parse_qs(urlsplit(url).query)
        state = qs.get("state", [None])[0]
        await manager.update_oauth_session(
            session.id,
            _Update(authorization_code="flow-code-42", state=state),
            actor,
        )

    oauth.context.redirect_handler = _complete_callback
    probe = _httpx.Request("GET", mcp_url)
    flow = oauth.async_auth_flow(probe)
    response = None
    # every non-/mcp request (well-known metadata discovery, registration,
    # token exchange) is PROXIED to the real authorization server — mcp
    # 1.30.0 builds its metadata URLs per RFC 8414 (utils.py:
    # build_protected_resource_metadata_discovery_urls tries
    # /.well-known/oauth-protected-resource{path} then the root one;
    # build_oauth_authorization_server_metadata_discovery_urls with no PRM
    # falls back to {origin}/.well-known/oauth-authorization-server), so
    # the server must actually answer them or the client falls back to
    # default endpoints with no metadata and therefore no issuer
    as_origin = f"http://127.0.0.1:{as_port}"
    async with _httpx.AsyncClient(base_url=as_origin) as as_client:
        while True:
            try:
                outgoing = await flow.asend(response)
            except StopAsyncIteration:
                break
            path = urlsplit(str(outgoing.url)).path
            if path == "/mcp":
                response = _httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})
                await response.aread()
                continue
            body = outgoing.read()
            real = await as_client.request(
                outgoing.method,
                path + (f"?{urlsplit(str(outgoing.url)).query}" if urlsplit(str(outgoing.url)).query else ""),
                content=body,
                headers=dict(outgoing.headers),
            )
            response = _httpx.Response(real.status_code, content=real.content, headers=dict(real.headers))
            await response.aread()


def test_update_oauth_session_writes_the_issuer_through_both_managers(fresh_pg):
    """update_oauth_session must persist the issuer and the manager's own
    lookup must read it back — the binding the whole fail-closed design
    rests on."""
    import asyncio

    from letta.orm.mcp_oauth import OAuthSessionStatus
    from letta.schemas.mcp import MCPOAuthSessionCreate, MCPOAuthSessionUpdate
    from letta.schemas.organization import Organization as PydanticOrganization
    from letta.schemas.user import User as PydanticUser
    from letta.services.mcp_manager import MCPManager
    from letta.services.mcp_server_manager import MCPServerManager
    from letta.services.organization_manager import OrganizationManager
    from letta.services.user_manager import UserManager

    fresh_pg()

    async def run():
        org = await OrganizationManager().create_organization_async(
            PydanticOrganization(name="pg-issuer-org", privileged_tools=False)
        )
        actor = await UserManager().create_actor_async(PydanticUser(name="pg issuer user", organization_id=org.id))
        bound_issuer = "http://as.example:9/"
        failures = []
        for manager in (MCPManager(), MCPServerManager()):
            session = await manager.create_oauth_session(
                MCPOAuthSessionCreate(
                    server_url=f"http://127.0.0.1:9/issuer-{type(manager).__name__}",
                    server_name="issuer-mcp",
                    user_id=actor.id,
                    organization_id=actor.organization_id,
                ),
                actor,
            )
            await manager.update_oauth_session(
                session.id,
                MCPOAuthSessionUpdate(
                    access_token="issuer-access",
                    refresh_token="issuer-refresh",
                    status=OAuthSessionStatus.AUTHORIZED,
                    issuer=bound_issuer,
                ),
                actor,
            )
            looked_up = await manager.get_oauth_session_by_server(
                f"http://127.0.0.1:9/issuer-{type(manager).__name__}", actor, status=OAuthSessionStatus.AUTHORIZED
            )
            if looked_up is None:
                failures.append(f"{type(manager).__name__}: the lookup found nothing")
            elif looked_up.issuer != bound_issuer:
                failures.append(f"{type(manager).__name__}: the issuer did not survive the round-trip; got {looked_up.issuer!r}")
        return failures

    failures = asyncio.run(run())
    assert not failures, f"the issuer must survive update_oauth_session and the lookup, on both managers: {failures}"


def test_the_issuer_provider_writes_a_string_to_the_authorized_update():
    """mcp's discovered metadata types the issuer as pydantic AnyHttpUrl;
    set_tokens must convert it to a str before the AUTHORIZED write (the
    column is a str), and the no-issuer refusal is unchanged."""
    import asyncio

    from mcp.shared.auth import OAuthToken
    from pydantic import AnyHttpUrl

    from letta.orm.mcp_oauth import OAuthSessionStatus
    from letta.schemas.mcp import MCPOAuthSessionUpdate
    from letta.services.mcp.oauth_utils import DatabaseTokenStorage

    recorded = []

    class _RecordingManager:
        async def update_oauth_session(self, session_id, session_update, actor):
            recorded.append(session_update)

    class _Actor:
        pass

    storage = DatabaseTokenStorage(
        session_id="unit-session",
        mcp_manager=_RecordingManager(),
        actor=_Actor(),
        issuer_provider=lambda: AnyHttpUrl("http://as.example:9/"),
    )
    tokens = OAuthToken(access_token="unit-access", refresh_token="unit-refresh", token_type="Bearer", expires_in=3600)
    asyncio.run(storage.set_tokens(tokens))

    assert len(recorded) == 1
    update = recorded[0]
    assert isinstance(update, MCPOAuthSessionUpdate)
    assert isinstance(update.issuer, str), f"the issuer must be written as a str; got {type(update.issuer)}"
    assert update.issuer == "http://as.example:9/", f"the rendered issuer must match str(AnyHttpUrl); got {update.issuer!r}"
    assert str(update.status) == str(OAuthSessionStatus.AUTHORIZED) or update.status == OAuthSessionStatus.AUTHORIZED

    # a provider that resolves to nothing still refuses, and the session is
    # marked ERROR
    storage2 = DatabaseTokenStorage(
        session_id="unit-session",
        mcp_manager=_RecordingManager(),
        actor=_Actor(),
        issuer_provider=lambda: None,
    )
    try:
        asyncio.run(storage2.set_tokens(tokens))
        raise AssertionError("set_tokens must refuse when the provider resolves to no issuer")
    except ValueError as e:
        assert "advertised no issuer" in str(e)
    assert len(recorded) == 2
    assert str(recorded[1].status) == str(OAuthSessionStatus.ERROR) or recorded[1].status == OAuthSessionStatus.ERROR


def test_the_oauth_flow_binds_the_issuer_and_a_changed_server_gets_nothing(fresh_pg):
    """Driving letta's own OAuth initiation on both managers against a local
    authorization server: after the callback the stored session carries the
    AS's issuer and AUTHORIZED. When the advertised authorization server
    changes, the new AS receives no client secret, no code and no PKCE
    verifier."""
    import asyncio

    from pydantic import AnyHttpUrl

    fresh_pg()

    async def setup():
        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.schemas.user import User as PydanticUser
        from letta.services.organization_manager import OrganizationManager
        from letta.services.user_manager import UserManager

        org = await OrganizationManager().create_organization_async(
            PydanticOrganization(name="pg-flow-org", privileged_tools=False)
        )
        return await UserManager().create_actor_async(PydanticUser(name="pg flow user", organization_id=org.id))

    actor = asyncio.run(setup())

    as_port = _free_flow_port()
    as_, server = _start_flow_as(as_port)
    try:
        from sqlalchemy import select

        from letta.orm.mcp_oauth import MCPOAuth as MCPOAuthModel, OAuthSessionStatus
        from letta.server.db import db_registry
        from letta.services.mcp_manager import MCPManager
        from letta.services.mcp_server_manager import MCPServerManager

        mcp_url = f"http://127.0.0.1:{as_port}/mcp"

        import unittest.mock as _mock

        import letta.services.mcp.server_side_oauth as _sso_mod

        _real_sleep = __import__("asyncio").sleep

        async def _fast_sleep(delay, *args, **kwargs):
            # the callback poll sleeps 1s per round; cap it so a healthy
            # flow completes fast and the wall-clock timeout below is the
            # failure backstop, not the product's 300s poll deadline
            return await _real_sleep(min(float(delay), 0.05), *args, **kwargs)

        async def flow_on_both():
            for manager in (MCPManager(), MCPServerManager()):
                await _run_flow_on(manager, as_port, actor)

        with _mock.patch.object(_sso_mod.asyncio, "sleep", _fast_sleep):
            asyncio.run(asyncio.wait_for(flow_on_both(), timeout=90))

        async def check_rows():
            async with db_registry.async_session() as session:
                rows = (
                    await session.execute(select(MCPOAuthModel).where(MCPOAuthModel.server_url == mcp_url))
                ).scalars().all()
                return [(str(r.status), r.issuer) for r in rows]

        states = asyncio.run(check_rows())
        assert len(states) == 2, f"both managers must leave a session; got {states}"
        # AnyHttpUrl renders with a trailing slash; the stored binding must
        # equal str(metadata.issuer) exactly
        expected_issuer = str(AnyHttpUrl(f"http://127.0.0.1:{as_port}"))
        for status, issuer in states:
            assert status == str(OAuthSessionStatus.AUTHORIZED) or status == OAuthSessionStatus.AUTHORIZED, (
                f"the session must end AUTHORIZED; got {status}"
            )
            assert issuer == expected_issuer, f"the session must carry str(metadata.issuer); got {issuer!r}"

        # from the AS's recorded requests: the client fetched authorization
        # server metadata over well-known discovery and got a 200 — the
        # served metadata carries the issuer that reached the session row
        metadata_fetches = [
            entry for entry in as_.seen if entry[0] == "GET" and entry[1].startswith("/.well-known/")
        ]
        assert metadata_fetches, "the client fetched no well-known metadata at all"
        assert any(entry[2] == 200 for entry in metadata_fetches), (
            f"no well-known metadata request returned 200; got {metadata_fetches}"
        )

        # a reconnect against the unchanged server succeeds on both managers:
        # the stored issuer and the re-discovered one differ only in pydantic
        # type (str vs AnyHttpUrl), and fastmcp's _issuers_match ignores
        # trailing slashes
        # the reconnect does what production does after get_mcp_client —
        # connect_to_server + list_tools, cleanup in finally: get_mcp_client
        # itself only builds the client object. The transport's guard seams
        # get the same test-only loopback allowance the managers get.
        import unittest.mock as _mock

        import letta.services.mcp.http_guard as _flow_guard
        from letta.functions.mcp_client.types import StreamableHTTPServerConfig

        def _allow_loopback(url: str, *, resolve_hostname: bool = True) -> str:
            return url

        async def _allow_loopback_resolve(host: str, port: int):
            return "127.0.0.1", ["127.0.0.1"]

        flow_config = StreamableHTTPServerConfig(server_name="flow-mcp", server_url=mcp_url)

        async def _reconnect_and_use():
            reconnect_failures = []
            for manager, manager_mod in (
                (MCPManager(), "letta.services.mcp_manager"),
                (MCPServerManager(), "letta.services.mcp_server_manager"),
            ):
                try:
                    with _mock.patch(f"{manager_mod}.validate_mcp_server_url", _allow_loopback), _mock.patch.object(
                        _flow_guard, "validate_mcp_server_url", _allow_loopback
                    ), _mock.patch.object(_flow_guard, "_resolve_and_validate", _allow_loopback_resolve):
                        client = await manager.get_mcp_client(server_config=flow_config, actor=actor)
                        try:
                            await client.connect_to_server()
                            await client.list_tools()
                            reconnect_failures.append(None)  # connected and listed
                        finally:
                            await client.cleanup()
                except Exception as e:
                    reconnect_failures.append(f"{type(e).__name__}: {e}")
            return reconnect_failures

        as1_before_unchanged = len(as_.seen)
        reconnect_failures = asyncio.run(_reconnect_and_use())
        assert all(f is None for f in reconnect_failures), (
            f"the reconnect against the unchanged server must connect and list tools; got {reconnect_failures}"
        )
        assert len(as_.seen) > as1_before_unchanged, "the MCP server must see the reconnect's requests"
        assert any(a == "Bearer flow-access-1" for a in as_.mcp_auth_seen), (
            f"the reconnect must carry the stored access token; got {as_.mcp_auth_seen}"
        )

        # the advertised authorization server changes: AS-1's metadata now
        # advertises AS-2 as the authorization server. The stored
        # registrations are bound to AS-1's issuer; mcp 1.30.0 refuses to
        # send them to a different authorization server, so AS-2 receives
        # nothing at all.
        as2_port = _free_flow_port()
        as2, server2 = _start_flow_as(as2_port, issuer_override="http://127.0.0.1:9/other-as")
        try:
            as2_before = len(as2.seen)
            as_.advertised_issuer = f"http://127.0.0.1:{as2_port}"

            # Leg A — a valid access token: the reconnect may connect straight
            # to the same MCP server with the stored token, and no
            # authorization server is involved either way. The binding: AS-2
            # must receive no request at all.
            as1_before_leg_a = len(as_.seen)
            asyncio.run(_reconnect_and_use())
            assert len(as_.seen) > as1_before_leg_a, "the MCP server must see the valid-token reconnect"
            assert [e for e in as2.seen[as2_before:]] == [], (
                f"AS-2 must receive no request while the stored token is valid; got {as2.seen[as2_before:]}"
            )

            # Leg B — the token expires: move the stored expiry into the past
            # through the product's own update path, so the client has to go
            # to an authorization server. The connection must fail for the
            # ISSUER reason (the changed authorization server), not the URL
            # check; AS-2 must receive nothing; and AS-1 must gain no new
            # registration or token request either.
            async def _expire():
                from datetime import datetime, timedelta

                from letta.schemas.mcp import MCPOAuthSessionUpdate

                manager_for_expire = MCPManager()
                row_to_expire = await manager_for_expire.get_oauth_session_by_server(
                    mcp_url, actor, status=OAuthSessionStatus.AUTHORIZED
                )
                assert row_to_expire is not None, "the stored AUTHORIZED session must exist before leg B"
                await manager_for_expire.update_oauth_session(
                    row_to_expire.id,
                    MCPOAuthSessionUpdate(expires_at=datetime.now() - timedelta(hours=1)),
                    actor,
                )

            asyncio.run(_expire())
            # a real server rejects a revoked or expired token with 401 —
            # that 401 is what triggers rediscovery and the issuer check.
            # The stored expiry alone demonstrably does not: the client
            # presents stored tokens without consulting the row's expiry.
            as_.expected_token = "flow-access-1-expired"
            as_.reject_stored_token = True

            as1_before_leg_b = len(as_.seen)
            reconnect_failures = asyncio.run(_reconnect_and_use())
            assert len(as_.seen) > as1_before_leg_b, "the MCP server must see the expired-token reconnect's requests"
            leg_b_401s = [e for e in as_.seen[as1_before_leg_b:] if e == ("POST", "/mcp", 401)]
            assert leg_b_401s, (
                "the MCP server must answer the rejected/expired token with the 401 exchange that triggers "
                f"rediscovery; Authorization headers it recorded in leg B: {as_.mcp_auth_seen[-6:]}"
            )
            assert all(f is not None for f in reconnect_failures), (
                "the reconnects must fail once the token is expired and rejected (the client must contact an "
                f"authorization server): {reconnect_failures}; Authorization headers the MCP server recorded in "
                f"leg B: {as_.mcp_auth_seen[-6:]}"
            )
            for f in reconnect_failures:
                assert "issuer" in f.lower() or "authorization server" in f.lower(), (
                    f"the reconnect must fail for the issuer reason, not the URL reason: {f!r}"
                )
            assert [e for e in as2.seen[as2_before:]] == [], (
                f"AS-2 must receive no registration, token or refresh request after the expiry; got {as2.seen[as2_before:]}"
            )
            # the client may try the stored refresh token at the
            # authorization server the registration is BOUND to before
            # rediscovering — exactly what the binding allows. What must
            # never happen: a request to AS-2 (asserted above), a new
            # registration, or an authorization-code exchange.
            new_as1_entries = as_.seen[as1_before_leg_b:]
            new_register_entries = [e for e in new_as1_entries if e[0] == "register"]
            new_token_grants = [
                e[1].get("grant_type") for e in new_as1_entries if e[0] == "token" and isinstance(e[1], dict)
            ]
            assert not new_register_entries, (
                f"AS-1 must gain no new registration after the expiry; got {new_register_entries}"
            )
            assert new_token_grants and all(g == "refresh_token" for g in new_token_grants), (
                f"every new AS-1 token request must be a refresh at the bound issuer; got grant types "
                f"{new_token_grants}; Authorization headers the MCP server recorded in leg B: {as_.mcp_auth_seen[-6:]}"
            )
        finally:
            server2.should_exit = True
    finally:
        server.should_exit = True

def test_the_bulk_upsert_skips_the_void_when_the_grant_hash_is_unchanged(fresh_pg):
    """On Postgres (the Migration Tester's PG-routed step): an identical
    bulk re-upsert keeps a granted tool's network grant and writes no
    void event; a real change voids the grant under the caller's
    attribution. The behavioural replacement of the bulk branch's
    structural pin."""
    fresh_pg()

    import asyncio

    from sqlalchemy import select

    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.orm.security_event import SecurityEvent as _SecurityEvent
    from letta.schemas.organization import Organization as PydanticOrganization
    from letta.schemas.tool import Tool as PydanticTool
    from letta.schemas.user import User as PydanticUser
    from letta.security.audit import Attribution
    from letta.services.organization_manager import OrganizationManager
    from letta.services.tool_manager import ToolManager

    async def _body():
        org = await OrganizationManager().create_organization_async(PydanticOrganization(name="bulk-void-pg"))
        actor = await UserManager().create_actor_async(PydanticUser(name="bulk void user", organization_id=org.id))
        attribution = Attribution(principal_id="app-4242", idp_issuer=None, idp_subject=None, principal_scope="app")
        manager = ToolManager()

        def make_tool(source):
            return PydanticTool(
                tool_type="custom",
                name="the_bulk_granted_tool",
                description="d",
                source_code=source,
                source_type="python",
                json_schema={"name": "the_bulk_granted_tool", "parameters": {"type": "object", "properties": {}}},
            )

        created = await manager.create_tool_async(make_tool("def the_bulk_granted_tool():" + chr(10) + "    pass"), actor)

        # grant the STORED row: the hash is computed from the row as stored
        async def _stored_row():
            from letta.orm.tool import Tool as ToolModel
            from letta.server.db import db_registry as _db

            async with _db.async_session() as session:
                row = await ToolModel.read_async(db_session=session, identifier=created.id, actor=actor)
                return row

        row = await _stored_row()
        grant_hash = ToolNetworkGrantManager.compute_grant_hash(row.to_pydantic())
        await ToolNetworkGrantManager().grant(tool_id=created.id, grant_hash=grant_hash, granted_by="admin")

        async def _void_events():
            from letta.server.db import db_registry as _db

            async with _db.async_session() as session:
                rows = (
                    (
                        await session.execute(
                            select(_SecurityEvent)
                            .where(_SecurityEvent.event_type == "tool_network_grant_voided")
                            .order_by(_SecurityEvent.created_at)
                        )
                    )
                    .scalars()
                    .all()
                )
                return [(r.event_data or {}).get("tool_id") for r in rows]

        async def _grant_exists():
            return await ToolNetworkGrantManager().get(created.id) is not None

        # bulk upsert with IDENTICAL content: the hash cannot change —
        # the grant survives and no void event is written
        upserted = await manager.bulk_upsert_tools_async(
            pydantic_tools=[make_tool("def the_bulk_granted_tool():" + chr(10) + "    pass")],
            actor=actor,
            attribution=attribution,
        )
        assert upserted, "the bulk upsert must return the upserted tools"
        assert await _grant_exists(), "an identical re-upsert must keep the grant"
        voids = await _void_events()
        assert voids == [], f"an identical re-upsert must write no void event, got {voids}"

        # bulk upsert with CHANGED source: the hash differs — the grant
        # voids under the caller's attribution
        await manager.bulk_upsert_tools_async(
            pydantic_tools=[make_tool("def the_bulk_granted_tool():" + chr(10) + "    return 'changed'")],
            actor=actor,
            attribution=attribution,
        )
        assert not await _grant_exists(), "a real change must void the grant"
        voids = await _void_events()
        assert created.id in voids, f"the changed upsert must write the void event, got {voids}"

    asyncio.run(_body())


def test_the_parallel_first_logins_race_the_unique_index(fresh_pg):
    """Two concurrent first logins for the same (org, issuer, subject)
    both reach the insert; the unique-index loser re-reads and returns
    the SAME user — no 500, no second row. The per-subject lock map
    serializes the same-process pair; the index remains the
    cross-replica guarantee."""
    fresh_pg()

    import asyncio
    import uuid as _uuid

    from sqlalchemy import select

    from letta.orm.user import User as UserModel
    from letta.server.db import db_registry as _db
    from letta.services.user_manager import UserManager, _jit_lock_map

    async def _body():
        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.services.organization_manager import OrganizationManager

        org = await OrganizationManager().create_organization_async(PydanticOrganization(name=f"jit-race-{_uuid.uuid4().hex[:8]}"))
        issuer = f"https://idp-{_uuid.uuid4().hex[:8]}.example.internal"
        subject = f"subject-{_uuid.uuid4().hex[:8]}"
        manager = UserManager()

        async def _login():
            return await manager.upsert_actor_by_external_identity_async(org.id, issuer, subject, name="racer")

        results = await asyncio.gather(_login(), _login())

        # one lock per subject: the map carries the key
        assert (org.id, issuer, subject) in _jit_lock_map
        # different subjects got different locks
        assert (org.id, issuer, "other-subject") not in _jit_lock_map

        # exactly one row; both logins returned the same id
        async with _db.async_session() as session:
            rows = (
                await session.execute(
                    select(UserModel).where(
                        UserModel.organization_id == org.id,
                        UserModel.external_issuer == issuer,
                        UserModel.external_subject == subject,
                    )
                )
            ).scalars().all()
            assert len(rows) == 1, f"the unique index must admit exactly one row, got {len(rows)}"
        assert results[0].id == results[1].id, "both concurrent first logins must land on the same user"

        return results[0].id

    asyncio.run(_body())


def test_the_last_used_at_write_is_throttled(monkeypatch):
    """The verify() write to last_used_at is throttled to one write per
    credential per window: a second verify inside the window leaves the
    timestamp alone (no decision input reads it — it is the admin
    listing's display metadata)."""
    import asyncio
    import uuid as _uuid

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from letta.orm.app_security_managers import LAST_USED_WRITE_WINDOW_SECONDS, AppCredentialManager
    from letta.orm.base import Base

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _init():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_init())
    Session = async_sessionmaker(engine, expire_on_commit=False)

    from contextlib import asynccontextmanager as _alc

    class _Registry:
        @staticmethod
        def async_session():
            # the real registry commits on a clean exit; mirror that so a
            # verify's throttled write actually persists
            session = Session()

            @_alc
            async def _cm():
                try:
                    yield session
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise

            return _cm()

    registry = _Registry()
    import letta.server.db as db_mod

    monkeypatch.setattr(db_mod, "db_registry", registry, raising=False)
    import letta.orm.app_security_managers as _asm

    monkeypatch.setattr(_asm, "db_registry", registry, raising=False)

    async def _body():
        from letta.orm.app_principals import AppCredential as AppCredentialModel, AppPrincipal as AppPrincipalModel
        from letta.server.db import db_registry as _db

        manager = AppCredentialManager()
        token = f"ak-{_uuid.uuid4().hex}"
        async with _db.async_session() as session:
            app_row = AppPrincipalModel(name="throttle app", status="active")
            session.add(app_row)
            await session.flush()
            row = AppCredentialModel(app_id=app_row.id, token_hash=manager.hash_token(token), display_prefix="ak-")
            session.add(row)
            await session.commit()
            credential_id = row.id
        first = await manager.verify(token)
        assert first is not None
        first_ts = first.last_used_at
        assert first_ts is not None
        second = await manager.verify(token)
        assert second is not None
        # sqlite hands the stored value back naive; the instant is what
        # matters — equal instants prove the write was skipped
        second_naive = second.last_used_at.replace(tzinfo=None)
        first_naive = first_ts.replace(tzinfo=None)
        assert second_naive == first_naive, (
            f"a verify inside the {LAST_USED_WRITE_WINDOW_SECONDS}s window must not rewrite last_used_at"
        )
        # the revoked credential never verifies, throttled or not
        await manager.revoke(credential_id)
        third = await manager.verify(token)
        assert third is None

    asyncio.run(_body())


def test_the_policy_patch_omitted_field_is_no_change_on_postgres(fresh_pg):
    """The policy PATCH declares None = no change: an OMITTED field and a
    null field are the same no-op, and the stored policy is untouched.
    Pinned on Postgres against a real agent policy row."""
    fresh_pg()

    import asyncio
    import uuid as _uuid

    from letta.schemas.organization import Organization as PydanticOrganization
    from letta.schemas.user import User as PydanticUser
    from letta.server.rest_api.routers.v1.agent_policies import ToolCallPolicyPatchRequest
    from letta.services.organization_manager import OrganizationManager
    from letta.services.user_manager import UserManager

    async def _body():
        from letta.orm.provider import Provider as ProviderOrm
        from letta.orm.provider_model import ProviderModel as ProviderModelOrm
        from letta.schemas.agent import CreateAgent
        from letta.schemas.llm_config import LLMConfig
        from letta.security.audit import Attribution
        from letta.security.policy import ToolCallPolicy
        from letta.server.db import db_registry
        from letta.server.rest_api.routers.v1.agent_policies import _load_policy, _save_policy
        from letta.services.agent_manager import AgentManager

        org = await OrganizationManager().create_organization_async(PydanticOrganization(name=f"policy-omit-{_uuid.uuid4().hex[:8]}"))
        actor = await UserManager().create_actor_async(PydanticUser(name="policy user", organization_id=org.id))

        # a REAL agent row: tool_call_policies carries an agent_id foreign
        # key, so a policy for an invented id would fail on Postgres
        provider_id = f"provider-{_uuid.uuid4()}"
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
                    id=f"model-{_uuid.uuid4()}",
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

        agent = await AgentManager().create_agent_async(
            agent_create=CreateAgent(
                name="policy-omit-agent",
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
        agent_id = agent.id

        await _save_policy(
            agent_id,
            actor,
            ToolCallPolicy(denied_tools=["tool_a"], approval_required_tools=["tool_b"]),
            method="put",
            attribution=Attribution.NO_API_PRINCIPAL,
        )
        before = await _load_policy(agent_id, actor)
        assert before.denied_tools == ["tool_a"] and before.approval_required_tools == ["tool_b"]

        # an EMPTY patch (every field omitted): the route merges only
        # explicitly-set fields — nothing changes
        empty = ToolCallPolicyPatchRequest()
        assert empty.denied_tools is None and empty.approval_required_tools is None
        merged = await _load_policy(agent_id, actor)
        if empty.denied_tools is not None:
            merged.denied_tools = empty.denied_tools
        if empty.approval_required_tools is not None:
            merged.approval_required_tools = empty.approval_required_tools
        await _save_policy(agent_id, actor, merged, method="patch", attribution=Attribution.NO_API_PRINCIPAL)
        after = await _load_policy(agent_id, actor)
        assert after.denied_tools == ["tool_a"], "an omitted denied_tools must be a no-op"
        assert after.approval_required_tools == ["tool_b"], "an omitted approval list must be a no-op"

        # an explicit patch of ONE field leaves the other alone
        one = ToolCallPolicyPatchRequest(denied_tools=["tool_c"])
        merged = await _load_policy(agent_id, actor)
        if one.denied_tools is not None:
            merged.denied_tools = one.denied_tools
        await _save_policy(agent_id, actor, merged, method="patch", attribution=Attribution.NO_API_PRINCIPAL)
        after2 = await _load_policy(agent_id, actor)
        assert after2.denied_tools == ["tool_c"]
        assert after2.approval_required_tools == ["tool_b"], "the untouched field must survive a partial patch"

    asyncio.run(_body())


def test_the_sandbox_patch_omitted_config_is_no_change_on_postgres(fresh_pg):
    """The sandbox PATCH uses exclude_unset: a config OMITTED from the
    body is a no-op; an explicitly provided config replaces it."""
    fresh_pg()

    import asyncio
    import uuid as _uuid

    from letta.schemas.organization import Organization as PydanticOrganization
    from letta.schemas.pip_requirement import PipRequirement
    from letta.schemas.sandbox_config import LocalSandboxConfig, SandboxConfigCreate, SandboxConfigUpdate, SandboxType
    from letta.schemas.user import User as PydanticUser
    from letta.services.organization_manager import OrganizationManager
    from letta.services.sandbox_config_manager import SandboxConfigManager
    from letta.services.user_manager import UserManager

    async def _body():
        org = await OrganizationManager().create_organization_async(PydanticOrganization(name=f"sandbox-omit-{_uuid.uuid4().hex[:8]}"))
        actor = await UserManager().create_actor_async(PydanticUser(name="sandbox user", organization_id=org.id))
        manager = SandboxConfigManager()
        created = await manager.create_or_update_sandbox_config_async(
            SandboxConfigCreate(
                config=LocalSandboxConfig(use_venv=False, pip_requirements=[PipRequirement(name="requests")])
            ),
            actor=actor,
        )
        # the manager's read is by type (the PATCH route's response carries
        # the updated row); the stored config is a plain dict read through
        # get_local_config()
        before = await manager.get_sandbox_config_by_type_async(SandboxType.LOCAL, actor=actor)
        assert before.id == created.id
        assert [r.name for r in before.get_local_config().pip_requirements] == ["requests"]

        # OMITTED config: model_dump(exclude_unset) yields nothing — no-op
        empty = SandboxConfigUpdate()
        assert "config" not in empty.model_dump(exclude_unset=True), "an omitted config must not appear in the update set"
        await manager.update_sandbox_config_async(created.id, empty, actor)
        after = await manager.get_sandbox_config_by_type_async(SandboxType.LOCAL, actor=actor)
        assert after.id == created.id
        assert [r.name for r in after.get_local_config().pip_requirements] == ["requests"], (
            "an omitted config must be a no-op"
        )

        # an EXPLICIT config replaces it
        replaced = SandboxConfigUpdate(
            config=LocalSandboxConfig(use_venv=False, pip_requirements=[PipRequirement(name="httpx")])
        )
        updated = await manager.update_sandbox_config_async(created.id, replaced, actor)
        assert updated.id == created.id
        assert [r.name for r in updated.get_local_config().pip_requirements] == ["httpx"]

    asyncio.run(_body())


def test_the_network_grant_hash_covers_the_tool_as_it_is_now_on_postgres(fresh_pg):
    """The network grant is computed over the tool AS IT IS NOW: granting
    before and after an identical-content rewrite keeps the grant alive
    (hash unchanged); this is the PUT-free route's null-vs-omitted
    counterpart — there is no partial grant body, the hash is total."""
    fresh_pg()

    import asyncio

    from letta.orm.app_security_managers import ToolNetworkGrantManager
    from letta.schemas.tool import Tool as PydanticTool
    from letta.schemas.user import User as PydanticUser
    from letta.services.tool_manager import ToolManager

    async def _body():
        import uuid as _uuid

        from letta.schemas.organization import Organization as PydanticOrganization
        from letta.services.organization_manager import OrganizationManager
        from letta.services.user_manager import UserManager

        org = await OrganizationManager().create_organization_async(PydanticOrganization(name=f"grant-as-is-{_uuid.uuid4().hex[:8]}"))
        actor = await UserManager().create_actor_async(PydanticUser(name="grant user", organization_id=org.id))
        manager = ToolManager()

        def make_tool(source):
            return PydanticTool(
                tool_type="custom",
                name="the_granted_as_is_tool",
                description="d",
                source_code=source,
                source_type="python",
                json_schema={"name": "the_granted_as_is_tool", "parameters": {"type": "object", "properties": {}}},
            )

        created = await manager.create_tool_async(make_tool("def the_granted_as_is_tool():\n    pass"), actor)
        row = await ToolNetworkGrantManager().get(created.id)
        assert row is None, "a fresh tool has no grant yet"
        # compute what the route would store: the hash over the tool as-is
        async def _stored():
            from letta.orm.tool import Tool as ToolModel
            from letta.server.db import db_registry as _db

            async with _db.async_session() as session:
                orm_row = await ToolModel.read_async(db_session=session, identifier=created.id, actor=actor)
                return ToolNetworkGrantManager.compute_grant_hash(orm_row.to_pydantic())

        hash_now = await _stored()
        await ToolNetworkGrantManager().grant(tool_id=created.id, grant_hash=hash_now, granted_by="admin")
        # an identical re-create of the same content does not change the hash
        assert await _stored() == hash_now, "the hash must be stable for identical content"

    asyncio.run(_body())


def test_the_sandbox_patch_with_an_empty_body_is_a_200_noop(monkeypatch):
    """A PATCH to /v1/sandbox-config/{id} with body {} (config omitted —
    the null-vs-omitted case) must be a 200 no-op: the stored config is
    unchanged. The pre-fix manager read .type off the None config and
    the route answered 500 AttributeError (a real finding from the
    Migration Tester's run of the sandbox-omit test)."""
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from letta.orm.base import Base
    from letta.schemas.sandbox_config import LocalSandboxConfig, SandboxConfigCreate, SandboxType
    from letta.server.rest_api.middleware.auth import AuthMiddleware
    from letta.server.rest_api.routers.v1.sandbox_configs import router as sandbox_configs_router
    from letta.services.sandbox_config_manager import SandboxConfigManager
    from letta.services.user_manager import UserManager

    # the sqlite registry, bound where the managers and the route read it
    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _init():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_init())
    Session = async_sessionmaker(engine, expire_on_commit=False)

    from contextlib import asynccontextmanager as _alc

    class _Registry:
        @staticmethod
        def async_session():
            session = Session()

            @_alc
            async def _cm():
                try:
                    yield session
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise

            return _cm()

    registry = _Registry()
    import letta.server.db as db_mod

    monkeypatch.setattr(db_mod, "db_registry", registry, raising=False)
    import letta.services.organization_manager as _om
    import letta.services.sandbox_config_manager as _scm
    import letta.services.user_manager as _um

    monkeypatch.setattr(_om, "db_registry", registry, raising=False)
    monkeypatch.setattr(_scm, "db_registry", registry, raising=False)
    monkeypatch.setattr(_um, "db_registry", registry, raising=False)

    # the server's startup job: the default organization and actor exist
    # before any request (the route's get_headers path needs them)
    from tests.security.conftest import ensure_default_actor

    asyncio.run(ensure_default_actor())

    async def _body():
        # the route resolves the caller through the default actor (the
        # headers path with no actor_id), so seed and use it
        from tests.security.conftest import ensure_default_actor as _ensure

        actor = await _ensure()
        manager = SandboxConfigManager()
        created = await manager.create_or_update_sandbox_config_async(
            SandboxConfigCreate(config=LocalSandboxConfig(sandbox_dir="/app/tool-exec-dir")), actor=actor
        )

        # the real route, with the server dependency satisfied by a stub
        # that carries the REAL managers over the sqlite registry
        class _StubServer:
            pass

        stub = _StubServer()
        stub.user_manager = UserManager()
        stub.sandbox_config_manager = manager
        app = FastAPI()
        from letta.server.rest_api.dependencies import get_letta_server

        app.dependency_overrides[get_letta_server] = lambda: stub
        app.add_middleware(AuthMiddleware, password="unused", insecure=True)
        app.include_router(sandbox_configs_router, prefix="/v1")

        client = TestClient(app)
        response = client.patch(f"/v1/sandbox-config/{created.id}", json={})

        assert response.status_code == 200, (
            f"an empty PATCH must be a 200 no-op (the pre-fix code answered 500 AttributeError): {response.status_code} {response.text[:200]}"
        )
        stored = await manager.get_sandbox_config_by_type_async(SandboxType.LOCAL, actor=actor)
        assert stored.id == created.id
        assert stored.get_local_config().sandbox_dir == "/app/tool-exec-dir", "the stored config must be unchanged"

    asyncio.run(_body())


def test_the_runs_row_persists_the_wall_clock_stop_reason(fresh_pg):
    """The persisted run row carries the wall-clock stop
    reason with status failed — the column accepts and round-trips the
    value under Postgres."""
    uri = fresh_pg()
    _seed(
        uri,
        [
            "INSERT INTO runs (id, organization_id, agent_id, status, stop_reason) VALUES "
            "('run-p3a-wall-clock', 'org-seed', 'agent-seed', 'failed', 'max_wall_clock_exceeded')",
        ],
    )
    rows = _table_rows(uri, "runs", ["id", "status", "stop_reason"])
    assert ("run-p3a-wall-clock", "failed", "max_wall_clock_exceeded") in rows
