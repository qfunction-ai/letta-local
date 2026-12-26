"""The provider-trace retention job.

Provider traces carry the RAW provider request and response, so they
must not live forever. This job deletes the traces older than the
retention window (default 7 days, `letta_telemetry_provider_trace_retention_days`).

The job runs on its OWN schedule, independent of the batch-polling
scheduler: the batch scheduler returns immediately unless
`enable_batch_job_polling` is on (it defaults to False), so a job
housed there would never run on a default deployment.

Leadership:
- Postgres: a DEDICATED advisory lock, distinct from the batch
  scheduler's (`letta/jobs/scheduler.py: ADVISORY_LOCK_KEY`), so the
  retention and the batch polling can both be leaders at once — they
  are different jobs.
- SQLite: no advisory locks, so the guard is a DATABASE row (a lock
  row in the same database), which holds across processes.
"""

from __future__ import annotations

import datetime
import os
import uuid
from typing import Optional

from letta.log import get_logger

logger = get_logger(__name__)

# the retention's OWN advisory lock key — distinct from the batch
# scheduler's 0x12345678ABCDEF00, so both jobs can lead at once
RETENTION_ADVISORY_LOCK_KEY = 0x12345678ABCDEF01

# the batch size for the hard delete
RETENTION_BATCH_SIZE = 1000

# the SQLite lock row: its id, and how long a row stays valid (a worker
# that dies mid-purge does not hold the row forever)
RETENTION_LOCK_ROW_ID = "provider-trace-retention"
RETENTION_LOCK_TTL_MINUTES = 30

# the HOLDER token: a per-process id. The row records who holds it, so
# a leader RENEWs its own row (it refreshes expires_at WHERE holder =
# me) and a worker that lost the row gives up the leadership instead
# of purging alongside the real leader.
_RETENTION_HOLDER = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"


async def purge_expired_provider_traces_async(
    session_factory,
    actor=None,
    now: Optional[datetime.datetime] = None,
    batch_size: int = RETENTION_BATCH_SIZE,
) -> dict:
    """Delete the provider traces older than the retention window.

    Returns the counts (the trace rows deleted, the metadata rows
    deleted). The deletion is committed PER BATCH, so a large backlog
    does not hold one long transaction.

    `DELETE ... WHERE id IN (SELECT id ... LIMIT n)` — a plain
    `DELETE ... LIMIT` is not valid Postgres.
    """
    from sqlalchemy import delete, func, select

    from letta.orm.provider_trace import ProviderTrace
    from letta.orm.provider_trace_metadata import ProviderTraceMetadata
    from letta.settings import telemetry_settings

    days = telemetry_settings.provider_trace_retention_days
    now = now or datetime.datetime.now(datetime.timezone.utc)
    cutoff = now - datetime.timedelta(days=days)

    traces_deleted = 0
    metadata_deleted = 0

    # The two purges are INDEPENDENT. The metadata purge used to sit
    # inside the trace purge's loop, after its break - so it only ran
    # when a full trace had expired. A database holding only metadata
    # rows (the common case: the trace rows go first, and the metadata
    # rows are what is left) never purged them.
    while True:
        async with session_factory() as session:
            ids = (
                (
                    await session.execute(
                        select(ProviderTrace.id)
                        .where(ProviderTrace.created_at < cutoff)
                        .limit(batch_size)
                    )
                )
                .scalars()
                .all()
            )
            if not ids:
                break
            deleted = (
                await session.execute(delete(ProviderTrace).where(ProviderTrace.id.in_(ids)))
            ).rowcount
            traces_deleted += deleted or 0
            await session.commit()

    while True:
        async with session_factory() as session:
            ids = (
                (
                    await session.execute(
                        select(ProviderTraceMetadata.id)
                        .where(ProviderTraceMetadata.created_at < cutoff)
                        .limit(batch_size)
                    )
                )
                .scalars()
                .all()
            )
            if not ids:
                break
            deleted = (
                await session.execute(delete(ProviderTraceMetadata).where(ProviderTraceMetadata.id.in_(ids)))
            ).rowcount
            metadata_deleted += deleted or 0
            await session.commit()

    # The rows with an EMPTY created_at: their age is unknown, so they
    # are NOT deleted by age — the purge does not delete what it cannot
    # date. (The comparison above already skips them: NULL < cutoff is
    # not true.) Their count is reported so the operator can see them.
    undated = 0
    try:
        async with session_factory() as session:
            undated = (
                await session.execute(
                    select(func.count()).select_from(ProviderTrace).where(ProviderTrace.created_at.is_(None))
                )
            ).scalar() or 0
    except Exception:
        undated = 0

    return {
        "traces_deleted": traces_deleted,
        "metadata_deleted": metadata_deleted,
        "cutoff": cutoff.isoformat(),
        "retention_days": days,
        "undated_traces": int(undated),
    }


async def record_retention_event_async(counts: dict, actor=None) -> None:
    """Write the retention audit event — COUNTS ONLY.

    No ids, no content, no payloads: the number of rows deleted, the
    cutoff and the retention window. One event per run (deployment
    scope), not per organization: the job runs once, for the whole
    deployment.
    """
    try:
        from letta.security.audit import NO_API_PRINCIPAL, AuditLogger, SecurityEventType, audit_log

        await audit_log(
            AuditLogger(),
            event_type=SecurityEventType.PROVIDER_TRACE_RETENTION,
            event_data={
                "traces_deleted": counts.get("traces_deleted", 0),
                "metadata_deleted": counts.get("metadata_deleted", 0),
                "cutoff": counts.get("cutoff"),
                "retention_days": counts.get("retention_days"),
            },
            scope="deployment",
            attribution=NO_API_PRINCIPAL,
        )
    except Exception:
        logger.warning("Failed to record the provider trace retention event", exc_info=True)


# --- the schedule ---


# the leader's state: the lock is HELD for the leader's lifetime, so the
# session that took it stays open (a pg_try_advisory_lock is
# session-scoped — closing the session releases the lock)
_retention_leader = False
# the connection that holds the advisory lock (Postgres) — kept open and
# checked out for the leader's lifetime
_retention_lock_connection = None
_retention_retry_task = None


async def start_retention_scheduler(server) -> bool:
    """Start the provider-trace retention job.

    Its OWN schedule and its OWN leader lock, independent of the batch
    polling scheduler (which returns immediately unless batch polling is
    enabled — a default deployment would never run a job housed there).

    The first purge is SCHEDULED, not awaited: startup does not wait for
    it, and a transient lock error never fails startup.

    Returns True when this process is the retention leader.
    """
    from apscheduler.triggers.interval import IntervalTrigger

    from letta.jobs.scheduler import scheduler
    from letta.settings import telemetry_settings

    global _retention_leader
    if _retention_leader:
        return True

    if await _try_acquire_retention_lock():
        _retention_leader = True
        scheduler.add_job(
            _run_retention,
            args=[server],
            trigger=IntervalTrigger(minutes=telemetry_settings.provider_trace_retention_interval_minutes, jitter=30),
            id="purge_provider_traces",
            name="Purge expired provider traces",
            replace_existing=True,
            next_run_time=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=1),
        )
        if not scheduler.running:
            scheduler.start()
        return True

    # not the leader: another instance purges. Keep trying — if the
    # leader exits, the deployment must not lose its retention.
    _start_retention_retry_loop(server)
    logger.info("The provider trace retention is led by another instance.")
    return False


def _start_retention_retry_loop(server) -> None:
    """Retry the leadership on an interval, like the batch scheduler's
    `_background_lock_retry_loop`: a non-leader that never retries stops
    the retention for the rest of the deployment's life when the leader
    exits."""
    global _retention_retry_task
    import asyncio

    if _retention_retry_task is not None:
        return

    async def _loop():
        global _retention_retry_task, _retention_leader
        from letta.settings import settings

        while True:
            try:
                await asyncio.sleep(settings.poll_lock_retry_interval_seconds)
                if _retention_leader:
                    break
                if await _try_acquire_retention_lock():
                    _retention_leader = True
                    await _register_retention_job(server)
                    logger.info("The provider trace retention acquired the leadership.")
                    break
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in the provider trace retention lock retry loop: {e}", exc_info=True)
        _retention_retry_task = None

    try:
        _retention_retry_task = asyncio.get_running_loop().create_task(_loop())
    except RuntimeError:
        _retention_retry_task = None


async def _register_retention_job(server) -> None:
    """Register the purge job on the scheduler (the leader's path)."""
    from apscheduler.triggers.interval import IntervalTrigger

    from letta.jobs.scheduler import scheduler
    from letta.settings import telemetry_settings

    scheduler.add_job(
        _run_retention,
        args=[server],
        trigger=IntervalTrigger(minutes=telemetry_settings.provider_trace_retention_interval_minutes, jitter=30),
        id="purge_provider_traces",
        name="Purge expired provider traces",
        replace_existing=True,
        next_run_time=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=1),
    )
    if not scheduler.running:
        scheduler.start()


async def _try_acquire_retention_lock() -> bool:
    """Take the retention's OWN advisory lock (Postgres).

    Postgres: `pg_try_advisory_lock` is SESSION-scoped, so the session
    that took it is kept OPEN for the leader's lifetime (the batch
    scheduler does the same with `_advisory_lock_session`); closing it
    would release the lock and let a second worker lead.

    SQLite: there are no advisory locks, so the guard is a LOCK ROW in
    the database — a row with a unique key and an expiry, inserted with
    a unique constraint so only one worker can hold it. A row that
    expired is taken over.

    A transient lock error never fails startup: the caller retries on
    the retry loop.
    """
    global _retention_lock_connection
    try:
        from sqlalchemy import text

        from letta.server import db as db_module

        if db_module.engine.dialect.name == "postgresql":
            # a DEDICATED CONNECTION, held open for the leader's
            # lifetime. A pg_try_advisory_lock is SESSION-scoped, so
            # the connection that took it must stay open and checked
            # out: a session's connection goes back to the pool when
            # the session commits, and the pool may then hand it to
            # another worker — which would then take the same lock
            # (it is already held on that connection) and lead too.
            # The transaction is committed (so none stays open) but
            # the connection itself is kept.
            conn = await db_module.engine.connect()
            result = await conn.execute(
                text("SELECT pg_try_advisory_lock(CAST(:lock_key AS bigint))"),
                {"lock_key": RETENTION_ADVISORY_LOCK_KEY},
            )
            acquired = bool(result.scalar())
            await conn.commit()
            if acquired:
                _retention_lock_connection = conn
            else:
                await conn.close()
            return acquired

        # SQLite: a lock ROW, which holds across processes
        return await _acquire_sqlite_lock_row()
    except Exception as e:
        # a transient lock error never fails startup
        logger.warning(f"Could not acquire the provider trace retention lock: {e}")
        return False


async def _acquire_sqlite_lock_row() -> bool:
    """Take the SQLite lock row (the cross-worker guard).

    The row has a unique key, so the INSERT is the lock: only one
    worker can win it. The row records the HOLDER (a per-process id)
    and an expiry. An expired row is taken over — the previous holder
    is gone.
    """
    from sqlalchemy import text

    from letta.server import db as db_module

    now = datetime.datetime.now(datetime.timezone.utc)
    expires = now + datetime.timedelta(minutes=RETENTION_LOCK_TTL_MINUTES)
    async with db_module.async_session_factory() as session:
        # the row is taken over when it expired
        await session.execute(
            text("DELETE FROM provider_trace_retention_lock WHERE id = :id AND expires_at < :now"),
            {"id": RETENTION_LOCK_ROW_ID, "now": now},
        )
        inserted = (
            await session.execute(
                text(
                    "INSERT INTO provider_trace_retention_lock (id, acquired_at, expires_at, holder) "
                    "VALUES (:id, :acquired_at, :expires_at, :holder) ON CONFLICT (id) DO NOTHING"
                ),
                {
                    "id": RETENTION_LOCK_ROW_ID,
                    "acquired_at": now,
                    "expires_at": expires,
                    "holder": _RETENTION_HOLDER,
                },
            )
        )
        await session.commit()
        return inserted.rowcount == 1


async def _renew_sqlite_lock_row() -> bool:
    """Renew the SQLite lock row's expiry — but only if WE still hold it.

    The row is refreshed WHERE id = ... AND holder = me. If it updates
    no row, another worker took the row (or the leadership moved), so
    this process gives up the leadership and skips the run: two leaders
    must never purge at once.

    Returns True when the leadership is still ours.
    """
    from sqlalchemy import text

    from letta.server import db as db_module

    now = datetime.datetime.now(datetime.timezone.utc)
    expires = now + datetime.timedelta(minutes=RETENTION_LOCK_TTL_MINUTES)
    async with db_module.async_session_factory() as session:
        renewed = (
            await session.execute(
                text(
                    "UPDATE provider_trace_retention_lock SET expires_at = :expires_at, acquired_at = :now "
                    "WHERE id = :id AND holder = :holder"
                ),
                {
                    "id": RETENTION_LOCK_ROW_ID,
                    "holder": _RETENTION_HOLDER,
                    "now": now,
                    "expires_at": expires,
                },
            )
        ).rowcount
        await session.commit()
        return bool(renewed)


async def _run_retention(server) -> None:
    """The retention job's body: renew the lock, purge, record the counts.

    The lock is RENEWED first: the row's expiry is refreshed only if
    this process still holds it. If it does not (another worker took
    the row, or the leadership moved), this process gives up the
    leadership and skips the run — two leaders must never purge at
    once.
    """
    try:
        from letta.server import db as db_module

        if db_module.engine.dialect.name != "postgresql" and not await _renew_sqlite_lock_row():
            global _retention_leader
            _retention_leader = False
            logger.info("The provider trace retention lost the lock row; skipping this run.")
            return
    except Exception as e:
        logger.error(f"Could not renew the provider trace retention lock: {e}", exc_info=True)
        return

    from letta.server import db as _db_module

    try:
        from letta.jobs.provider_trace_retention import (
            purge_expired_provider_traces_async,
            record_retention_event_async,
        )

        db_registry = _db_module.db_registry

        counts = await purge_expired_provider_traces_async(db_registry.async_session)

        logger.info(
            "Provider trace retention: %s traces and %s metadata rows deleted",
            counts.get("traces_deleted"),
            counts.get("metadata_deleted"),
        )
        await record_retention_event_async(counts)
    except Exception:
        logger.error("The provider trace retention job failed", exc_info=True)

    # after the traces, and also if they failed
    try:
        from letta.jobs.security_event_retention import delete_old_security_events, record_the_deletion

        counts = await delete_old_security_events(_db_module.db_registry.async_session)
        logger.info("Security event retention: %s events deleted", counts["events_deleted"])
        if counts["events_deleted"]:
            await record_the_deletion(counts)
    except Exception:
        logger.error("The security event retention job failed", exc_info=True)
