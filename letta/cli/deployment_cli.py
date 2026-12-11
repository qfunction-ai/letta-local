"""v0.16.44: `letta deployment preflight` — converge stored secrets to the
current encryption key, guarded by a key-check row.

One-off (idempotent) admin command, run by startup.sh after the database
migration and available standalone:

    docker exec <container> letta deployment preflight

Postgres only — anything else skips with exit 0. With no encryption key
configured it also skips with exit 0 (no default change: preflight never
creates a key).

Ordering, all inside one fixed-key advisory lock on a dedicated
connection (so two servers or a server and an operator cannot interleave):

1. classify every stored secret (read-only, reusing secrets_cli's scan
   and classification);
2. key check via the deployment_state row `encryption_key_check`:
   present, it must decrypt to the fixed probe constant — anything else
   exits 2 ("not the key the database was encrypted with"); absent, up to
   5 marked rows per table are decrypted as a spot check and any failure
   exits 2;
3. ambiguous rows still present exit 3 (counts and `table.column id=…`
   only), before anything is written;
4. the rewrite runs (`_apply` + `_apply_legacy`, progress every 100
   rows), and only after it succeeds the check row is written through
   DeploymentStateManager;
5. re-runs with a valid check row and nothing to rewrite make zero
   writes.

Exit codes: 0 ok or skipped; 2 key mismatch; 3 ambiguous; 4 lock
timeout; 1 other. No tracebacks. No value, key material, or the probe
constant ever reaches stdout, stderr or the logs.
"""

import asyncio

import typer

from letta.helpers.crypto_utils import ENCRYPTION_MARKER, CryptoUtils
from letta.log import get_logger

logger = get_logger(__name__)

deployment_app = typer.Typer(help="Deployment-wide convergence commands (v0.16.44).")

# A fixed 64-bit advisory-lock key (arbitrary constant, same style as the
# scheduler's). Held on a dedicated connection for the whole preflight run.
PREFLIGHT_LOCK_KEY = 0x1604444_00000001

# deployment_state key for the check row, and the fixed plaintext the row
# must decrypt to. The constant is never printed or logged.
KEY_CHECK_STATE_KEY = "encryption_key_check"
KEY_CHECK_PROBE = "letta-deployment-key-check-probe-v0.16.44"

# The user-facing mismatch message, shared with app.py's lifespan (which
# refuses to serve on the same condition).
KEY_MISMATCH_MESSAGE = "the configured encryption key is not the key the database was encrypted with"

LOCK_WAIT_LOG_SECONDS = 10
LOCK_TIMEOUT_SECONDS = 600
KEY_CHECK_PROBE_ROWS = 5
PREFLIGHT_PROGRESS_EVERY = 100


def is_postgres_deployment() -> bool:
    from letta.settings import DatabaseChoice, settings

    return settings.database_engine is DatabaseChoice.POSTGRES


def _open_lock_connection(uri: str):
    """A dedicated sync connection for the advisory lock (pg8000 via the
    shared URI conversion; a plain postgresql:// URI works)."""
    from sqlalchemy import create_engine

    from letta.database_utils import get_database_uri_for_context

    sync_uri = get_database_uri_for_context(uri, "sync")
    engine = create_engine(sync_uri)
    return engine, engine.connect()


def _try_advisory_lock(conn) -> bool:
    from sqlalchemy import text

    result = conn.execute(text("SELECT pg_try_advisory_lock(CAST(:key AS bigint))"), {"key": PREFLIGHT_LOCK_KEY})
    conn.commit()
    return bool(result.scalar())


def _release_advisory_lock(conn) -> None:
    from sqlalchemy import text

    try:
        conn.execute(text("SELECT pg_advisory_unlock(CAST(:key AS bigint))"), {"key": PREFLIGHT_LOCK_KEY})
        conn.commit()
    except Exception as e:  # noqa: BLE001 — releasing must never mask the run's outcome
        logger.warning(f"deployment preflight: releasing the advisory lock failed ({type(e).__name__})")


async def key_check_status_async() -> tuple:
    """Read-only: ("ok"|"absent"|"mismatch", message). The mismatch message
    names the key source, never any value."""
    from letta.settings import settings

    _, source = settings.resolved_encryption_key()
    from letta.orm.deployment_state import DeploymentStateManager

    stored = await DeploymentStateManager().get(KEY_CHECK_STATE_KEY)
    if stored is None:
        return "absent", ""
    try:
        probe = CryptoUtils.decrypt(stored)
    except ValueError:
        return "mismatch", f"{KEY_MISMATCH_MESSAGE} (the check row does not decrypt; key source: {source})"
    if probe != KEY_CHECK_PROBE:
        return "mismatch", f"{KEY_MISMATCH_MESSAGE} (key source: {source})"
    return "ok", ""


async def _probe_marked_rows_async() -> tuple:
    """No check row yet: spot-check up to KEY_CHECK_PROBE_ROWS marked rows
    per table with the resolved key. Returns (ok, message)."""
    from letta.settings import settings

    _, source = settings.resolved_encryption_key()
    from letta.cli.secrets_cli import _scan_tables

    per_table: dict = {}
    async for table, _col, _row_id, value in _scan_tables():
        if not value.startswith(ENCRYPTION_MARKER):
            continue
        if per_table.get(table, 0) >= KEY_CHECK_PROBE_ROWS:
            continue
        per_table[table] = per_table.get(table, 0) + 1
        try:
            CryptoUtils.decrypt(value)
        except ValueError:
            return False, f"{KEY_MISMATCH_MESSAGE} (a stored secret in {table} does not decrypt; key source: {source})"
    return True, ""


async def _preflight_async() -> int:
    from letta.settings import settings

    uri = settings.letta_pg_uri
    if not is_postgres_deployment() or "postgres" not in uri.lower():
        logger.info("deployment preflight skipped: not a Postgres deployment")
        return 0

    engine, lock_conn = _open_lock_connection(uri)
    try:
        acquired = _try_advisory_lock(lock_conn)
        waited = 0
        while not acquired:
            logger.info("deployment preflight: waiting for the deployment advisory lock")
            if waited >= LOCK_TIMEOUT_SECONDS:
                logger.error("deployment preflight: timed out waiting for the deployment advisory lock")
                return 4
            await asyncio.sleep(LOCK_WAIT_LOG_SECONDS)
            waited += LOCK_WAIT_LOG_SECONDS
            acquired = _try_advisory_lock(lock_conn)

        key, _key_source = settings.resolved_encryption_key()

        from letta.cli.secrets_cli import _RowClass, _apply, _dry_run
        from letta.orm.deployment_state import DeploymentStateManager

        # The plaintext opt-out cannot be used on a database that is already
        # encrypted (the check row exists): refuse before anything happens.
        # The check only matters when there is NO key — with a key the run
        # encrypts normally and the opt-out is ignored.
        if settings.allow_plaintext_secrets:
            if key:
                logger.warning("deployment preflight: the plaintext opt-out is ignored because an encryption key is configured")
            else:
                existing_row = await DeploymentStateManager().get(KEY_CHECK_STATE_KEY)
                if existing_row is not None:
                    logger.error("deployment preflight: this database is encrypted; the plaintext opt-out cannot be used on it")
                    return 2

        if not key:
            logger.info("deployment preflight skipped: no encryption key is configured")
            return 0

        # 1. classify — read-only, before anything is written
        classification = await _dry_run()
        counts = classification["counts"]
        ambiguous_rows = classification["ambiguous_rows"]
        legacy = classification["legacy"]
        plaintext_n = counts[_RowClass.PLAINTEXT]
        unmarked_n = counts[_RowClass.UNMARKED_ENCRYPTED]
        legacy_n = legacy["move"] + legacy["clear"]
        kept_n = legacy["kept"]

        # 2. key check (no writes)
        status, message = await key_check_status_async()
        if status == "mismatch":
            logger.error(f"deployment preflight: {message}")
            return 2
        if status == "absent":
            ok, probe_message = await _probe_marked_rows_async()
            if not ok:
                logger.error(f"deployment preflight: {probe_message}")
                return 2

        # 3. ambiguous rows refuse before any write (counts and row
        #    identifiers only)
        if ambiguous_rows:
            logger.error(
                "deployment preflight: ambiguous stored secrets need a manual decision "
                f"(plaintext={plaintext_n} unmarked={unmarked_n} legacy_move={legacy['move']} "
                f"legacy_clear={legacy['clear']} kept={kept_n} ambiguous={len(ambiguous_rows)})"
            )
            for row_ref in ambiguous_rows:
                logger.error(f"deployment preflight ambiguous row: {row_ref}")
            return 3

        # 4. rewrite, then the check row LAST
        to_rewrite = plaintext_n + unmarked_n
        logger.info(
            "deployment preflight counts: "
            f"plaintext={plaintext_n} unmarked_encrypted={unmarked_n} legacy_move={legacy['move']} "
            f"legacy_clear={legacy['clear']} kept={kept_n} marked={classification['marked']}"
        )
        if to_rewrite == 0 and legacy_n == 0:
            logger.info("deployment preflight: nothing to rewrite")
        else:
            rewritten = 0

            def progress() -> None:
                nonlocal rewritten
                rewritten += 1
                if rewritten % PREFLIGHT_PROGRESS_EVERY == 0:
                    logger.info(f"deployment preflight: re-encrypted {rewritten} rows so far")

            await _apply(treat_ambiguous=False, progress=progress)
            logger.info(f"deployment preflight: re-encrypted {rewritten} rows")
        if status == "absent":
            from letta.orm.deployment_state import DeploymentStateManager

            await DeploymentStateManager().set_if_absent(KEY_CHECK_STATE_KEY, CryptoUtils.encrypt(KEY_CHECK_PROBE))
            logger.info("deployment preflight: wrote the encryption key check row")
        logger.info("deployment preflight: ok")
        return 0
    finally:
        _release_advisory_lock(lock_conn)
        lock_conn.close()
        engine.dispose()
        # asyncpg connections are bound to the event loop they were opened
        # on; the command is about to exit, so release the shared pool —
        # a second asyncio.run in the same process (tests, operators) then
        # starts fresh connections instead of hitting loop-bound ones.
        from letta.server.db import engine as shared_async_engine

        await shared_async_engine.dispose()


@deployment_app.command(name="preflight")
def preflight() -> None:
    """Converge stored secrets to the current encryption key, then record a
    key check. Postgres only; skips with exit 0 elsewhere or without a key.
    Exits: 0 ok/skip, 2 key mismatch, 3 ambiguous rows, 4 lock timeout,
    1 other."""
    try:
        code = asyncio.run(_preflight_async())
    except Exception as e:  # no tracebacks — the failure class only
        logger.error(f"deployment preflight failed ({type(e).__name__})")
        raise typer.Exit(1) from None
    raise typer.Exit(code)


@deployment_app.command(name="maintenance")
def maintenance(
    reason: str = typer.Option(..., "--reason", help="Why maintenance mode is active: key_mismatch or ambiguous_secrets."),
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8283, "--port"),
) -> None:
    """Serve the maintenance 503 state in the foreground (startup.sh runs
    this when the preflight stops with 2 or 3, so the container stays up
    and `docker exec … letta …` works while Postgres holds the data)."""
    from letta.server.maintenance import REASON_AMBIGUOUS_SECRETS, REASON_KEY_MISMATCH, run_maintenance_server

    if reason not in (REASON_KEY_MISMATCH, REASON_AMBIGUOUS_SECRETS):
        raise typer.BadParameter("--reason must be key_mismatch or ambiguous_secrets")
    run_maintenance_server(host, port, reason)


async def _legacy_plaintext_left(session) -> int:
    """How many legacy plaintext values remain in the secret tables' legacy
    columns — the next preflight re-encrypts those with the new key and
    clears the columns. A count only; values are never read here."""
    from letta.cli.secrets_cli import LEGACY_COLUMNS, legacy_present_sql
    from sqlalchemy import text

    total = 0
    for table, legacy, _enc, kind in LEGACY_COLUMNS:
        row = await session.execute(text(f"SELECT count(*) FROM {table} WHERE {legacy_present_sql(table, legacy, kind)}"))
        total += int(row.scalar() or 0)
    return total


async def _write_key_reset_event(session, mode: str, nulled: dict, legacy_left: int) -> None:
    """The key-reset audit record, in the caller's transaction (the reset
    and its record commit or roll back together). Counts only: the mode,
    the values nulled per table.column, the legacy rows left, and via.
    Never a key, a value or a key-file path. Raises on failure — this
    event does not take the fail-open path."""
    from letta.security.audit import AuditLogger, SecurityEventType

    await AuditLogger().log(
        event_type=SecurityEventType.ENCRYPTION_KEY_RESET.value,
        event_data={"mode": mode, "nulled": nulled, "legacy_rows_left": legacy_left, "via": "cli"},
        scope="deployment",
        principal_id="admin",
        principal_scope="deployment",
        session=session,
    )


async def _key_reset_async(discard_secrets: bool, yes: bool) -> int:
    """Shared lock and flow with the preflight. Zero encrypted rows: write
    a new check row with the current key (a lost key on an empty database).
    Encrypted rows: refuse unless --discard-secrets --yes — without --yes
    it is a dry run (counts per table.column only). With both flags, every
    *_enc column in SECRET_TABLES is set to NULL (legacy plaintext columns
    and every other table stay untouched; the next preflight re-encrypts
    the legacy rows with the new key), then a new check row is written."""
    from letta.cli.secrets_cli import SECRET_TABLES
    from letta.settings import settings

    uri = settings.letta_pg_uri
    if not is_postgres_deployment() or "postgres" not in uri.lower():
        logger.info("deployment key-reset skipped: not a Postgres deployment")
        return 0
    key, _key_source = settings.resolved_encryption_key()
    if not key:
        logger.info("deployment key-reset skipped: no encryption key is configured")
        return 0

    from sqlalchemy import text

    engine, lock_conn = _open_lock_connection(uri)
    try:
        acquired = _try_advisory_lock(lock_conn)
        waited = 0
        while not acquired:
            logger.info("deployment key-reset: waiting for the deployment advisory lock")
            if waited >= LOCK_TIMEOUT_SECONDS:
                logger.error("deployment key-reset: timed out waiting for the deployment advisory lock")
                return 4
            await asyncio.sleep(LOCK_WAIT_LOG_SECONDS)
            waited += LOCK_WAIT_LOG_SECONDS
            acquired = _try_advisory_lock(lock_conn)

        from letta.orm.deployment_state import DeploymentStateManager

        # counts per table.column of rows holding an encrypted value
        counts: dict[str, int] = {}
        total = 0
        async with _maintenance_free_session() as session:
            for table, cols in SECRET_TABLES.items():
                for _attr, column in cols:
                    row = (
                        await session.execute(
                            text(f"SELECT count(*) FROM {table} WHERE {column} IS NOT NULL AND {column} != ''")
                        )
                    ).scalar()
                    counts[f"{table}.{column}"] = int(row or 0)
                    total += int(row or 0)

        if total == 0:
            logger.info("deployment key-reset: no encrypted rows; writing a new key check row with the current key")
            async with _maintenance_free_session() as session:
                await DeploymentStateManager().set(KEY_CHECK_STATE_KEY, CryptoUtils.encrypt(KEY_CHECK_PROBE), session=session)
                await _write_key_reset_event(
                    session,
                    mode="empty_db_check_written",
                    nulled={},
                    legacy_left=await _legacy_plaintext_left(session),
                )
                await session.commit()
            logger.info("deployment key-reset: wrote the encryption key check row")
            return 0

        # The current key must NOT be able to read this database — reset is
        # for a LOST key. If the check row decrypts with the current key,
        # or (without a check row) the spot check of marked rows decrypts,
        # nothing here needs resetting and discarding would destroy
        # readable secrets.
        stored = await DeploymentStateManager().get(KEY_CHECK_STATE_KEY)
        reads = False
        if stored is not None:
            try:
                CryptoUtils.decrypt(stored)
                reads = True
            except Exception:
                reads = False
        else:
            reads = await _marked_rows_decrypt_with_current_key()
        if reads:
            logger.warning(
                "deployment key-reset: the configured key reads this database; nothing to reset — use `letta deployment preflight`"
            )
            return 2

        logger.warning(
            "deployment key-reset: %d encrypted row value(s) present — refusing without --discard-secrets --yes "
            "(counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()) + ")",
            total,
        )
        if not (discard_secrets and yes):
            logger.warning(
                "deployment key-reset: dry run only (no writes). Re-run with --discard-secrets --yes to NULL every "
                "encrypted value in the secret tables (legacy plaintext columns and all other tables are kept; "
                "the next preflight re-encrypts the legacy rows with the new key) and write a new key check row."
            )
            return 2

        async with _maintenance_free_session() as session:
            nulled: dict[str, int] = {}
            for table, cols in SECRET_TABLES.items():
                for _attr, column in cols:
                    await session.execute(text(f"UPDATE {table} SET {column} = NULL WHERE {column} IS NOT NULL"))
                    nulled[f"{table}.{column}"] = int(counts.get(f"{table}.{column}", 0))
            await DeploymentStateManager().set(KEY_CHECK_STATE_KEY, CryptoUtils.encrypt(KEY_CHECK_PROBE), session=session)
            # the reset and its record commit or roll back together — these
            # events do not take the fail-open path
            await _write_key_reset_event(session, mode="discarded", nulled=nulled, legacy_left=await _legacy_plaintext_left(session))
            await session.commit()
        logger.info("deployment key-reset: nulled every encrypted value in the secret tables; legacy plaintext columns untouched")
        logger.info("deployment key-reset: wrote a new encryption key check row with the current key")
        return 0
    finally:
        _release_advisory_lock(lock_conn)
        lock_conn.close()
        engine.dispose()
        from letta.server.db import engine as shared_async_engine

        await shared_async_engine.dispose()


async def _marked_rows_decrypt_with_current_key() -> bool:
    """Spot check (no check row present): sample marked values from the
    secret tables; True as soon as ONE decrypts with the current key.
    Values never leave this function — no logging of row data."""
    from sqlalchemy import text

    from letta.cli.secrets_cli import SECRET_TABLES
    from letta.helpers.crypto_utils import ENCRYPTION_MARKER

    async with _maintenance_free_session() as session:
        for table, cols in SECRET_TABLES.items():
            for _attr, column in cols:
                rows = (
                    await session.execute(
                        text(
                            f"SELECT {column} FROM {table} "
                            f"WHERE {column} IS NOT NULL AND {column} LIKE :m LIMIT 20"
                        ),
                        {"m": ENCRYPTION_MARKER + "%"},
                    )
                ).scalars()
                for value in rows:
                    try:
                        CryptoUtils.decrypt(value)
                        return True
                    except Exception:
                        continue
    return False


def _maintenance_free_session():
    """A session context manager on a fresh engine bound to the CURRENT
    settings URI (the global db_registry's engine is created once and would
    answer for a stale database)."""
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _ctx():
        from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

        from letta.database_utils import get_database_uri_for_context
        from letta.settings import settings as _settings

        engine = create_async_engine(get_database_uri_for_context(_settings.letta_pg_uri, "async"))
        try:
            factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
            async with factory() as session:
                yield session
        finally:
            await engine.dispose()

    return _ctx()


@deployment_app.command(name="key-reset")
def key_reset(
    discard_secrets: bool = typer.Option(
        False,
        "--discard-secrets",
        help="With encrypted rows present: NULL every encrypted value in the secret tables (legacy plaintext columns and all other tables are kept). Requires --yes.",
    ),
    yes: bool = typer.Option(False, "--yes", help="Confirmation flag for --discard-secrets."),
) -> None:
    """Recover a lost encryption key: write a new key check with the
    current key. On an empty database (no encrypted rows) this just writes
    the check. With encrypted rows it refuses unless --discard-secrets
    --yes is given; without --yes it is a dry run (counts per table.column
    only, no writes). Runs under the same advisory lock as the preflight.
    Exits: 0 done/skip, 2 refused (flags missing), 4 lock timeout, 1
    other."""
    try:
        code = asyncio.run(_key_reset_async(discard_secrets, yes))
    except Exception as e:  # no tracebacks — the failure class only
        logger.error(f"deployment key-reset failed ({type(e).__name__})")
        raise typer.Exit(1) from None
    raise typer.Exit(code)


async def verify_key_check_async() -> None:
    """Read-only server-side check (app.py lifespan, Postgres, before
    ready): with the check row present, refuse to serve on a mismatch with
    the same message the CLI exits 2 for; with NO key and the plaintext
    opt-out, refuse when the row exists (the database is encrypted — the
    opt-out cannot be used on it); without a check row, warn once. Never
    writes. Read errors propagate: the server must not serve when it
    cannot verify."""
    from letta.settings import settings

    if not is_postgres_deployment():
        return
    key, _source = settings.resolved_encryption_key()
    if not key:
        if settings.allow_plaintext_secrets:
            from letta.orm.deployment_state import DeploymentStateManager

            stored = await DeploymentStateManager().get(KEY_CHECK_STATE_KEY)
            if stored is not None:
                logger.error("deployment preflight: this database is encrypted; the plaintext opt-out cannot be used on it")
                raise RuntimeError("This database is encrypted; the plaintext opt-out cannot be used on it. Remove LETTA_ALLOW_PLAINTEXT_SECRETS and set LETTA_ENCRYPTION_KEY.")
        return
    status, message = await key_check_status_async()
    if status == "mismatch":
        logger.error(f"deployment preflight: {message}")
        raise RuntimeError(f"deployment preflight: {message}")
    if status == "absent":
        logger.warning("deployment preflight: no encryption key check row found — run `letta deployment preflight` to write one")


def preflight_exit_meaning(code: int) -> str:
    """What a non-zero preflight exit means (for startup.sh callers and
    tests of the static wiring)."""
    return {
        2: KEY_MISMATCH_MESSAGE,
        3: "ambiguous stored secrets need a manual decision (see the preflight log)",
        4: "timed out waiting for the deployment advisory lock",
    }.get(code, "deployment preflight failed")
