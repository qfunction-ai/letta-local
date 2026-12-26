"""Deletes old security events. It runs after the deletion of the provider traces, on the same schedule and under the same leader.

These events are the audit log, so a wrong clock must never delete much of it: a year ahead, every event would be old at once.
The job therefore remembers up to which date it has deleted, in a table with one row, and moves that date on slowly:

- by at most ten times the time that has passed since its last run in this process, on a clock that can't jump;
- never past now minus the retention. A date that lies later isn't used at all;
- not in the first run after a start. If there's no date yet, it begins at the oldest event;
- not in a run before which the clock was changed by more than an hour.
"""

import datetime
import time
from typing import NamedTuple, Optional

from sqlalchemy import delete, func, select

from letta.log import get_logger
from letta.orm.security_event import SecurityEvent
from letta.orm.security_event_retention_state import SecurityEventRetentionState

logger = get_logger(__name__)

BATCH_SIZE = 1000
TIMES_FASTER = 10
A_JUMP = datetime.timedelta(hours=1)


class _Moment(NamedTuple):
    wall: datetime.datetime
    monotonic: float


_the_last_run: Optional[_Moment] = None


def _with_its_zone(a_date: Optional[datetime.datetime]) -> Optional[datetime.datetime]:
    """SQLite gives dates back without their zone. They are UTC."""
    return a_date.replace(tzinfo=datetime.timezone.utc) if a_date is not None and a_date.tzinfo is None else a_date


async def delete_old_security_events(session_factory, now: Optional[_Moment] = None) -> dict:
    """Counts of what was deleted. Each batch is committed by itself."""
    from letta.settings import telemetry_settings

    global _the_last_run
    now = now or _Moment(datetime.datetime.now(datetime.timezone.utc), time.monotonic())
    the_last_run, _the_last_run = _the_last_run, now
    the_days = telemetry_settings.security_event_retention_days
    the_counts = {"events_deleted": 0, "batches": 0, "cutoff": None, "retention_days": the_days}

    the_passed = datetime.timedelta(seconds=now.monotonic - the_last_run.monotonic) if the_last_run else datetime.timedelta(0)
    if the_last_run and abs(now.wall - the_last_run.wall - the_passed) > A_JUMP:
        logger.warning("No security events were deleted this time: the clock of this server was changed by more than an hour.")
        return the_counts

    async with session_factory() as session:
        the_row = await session.get(SecurityEventRetentionState, SecurityEventRetentionState.THE_ONE)
        if the_row is None:
            # min() leaves out events without a date. Nobody knows how old those are, so they stay
            the_oldest = _with_its_zone((await session.execute(select(func.min(SecurityEvent.created_at)))).scalar())
            if the_oldest is not None:
                session.add(SecurityEventRetentionState(id=SecurityEventRetentionState.THE_ONE, deleted_before=the_oldest))
                await session.commit()
            return the_counts
        the_date = _with_its_zone(the_row.deleted_before)

    the_latest = now.wall - datetime.timedelta(days=the_days)
    the_new_date = min(the_date + the_passed * TIMES_FASTER, the_latest)
    if the_new_date <= the_date:
        return the_counts

    while True:
        async with session_factory() as session:
            the_ids = (await session.execute(select(SecurityEvent.id).where(SecurityEvent.created_at < the_new_date).limit(BATCH_SIZE))).scalars().all()
            if not the_ids:
                break
            await session.execute(delete(SecurityEvent).where(SecurityEvent.id.in_(the_ids)))
            await session.commit()
        the_counts["events_deleted"] += len(the_ids)
        the_counts["batches"] += 1

    async with session_factory() as session:
        (await session.get(SecurityEventRetentionState, SecurityEventRetentionState.THE_ONE)).deleted_before = the_new_date
        await session.commit()
    return the_counts | {"cutoff": the_new_date.isoformat()}


async def record_the_deletion(the_counts: dict) -> None:
    """The log says itself what is missing from it: how many events, and up to which date. Nothing about their contents."""
    from letta.security.audit import NO_API_PRINCIPAL, AuditLogger, SecurityEventType, audit_log

    await audit_log(
        AuditLogger(),
        event_type=SecurityEventType.SECURITY_EVENT_RETENTION,
        event_data={k: the_counts[k] for k in ("events_deleted", "cutoff", "retention_days")},
        scope="deployment",
        attribution=NO_API_PRINCIPAL,
    )
