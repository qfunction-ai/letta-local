"""Old security events are deleted, and a wrong clock deletes little."""

import datetime
import itertools

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import letta.jobs.security_event_retention as the_job
from letta.jobs.security_event_retention import _Moment, delete_old_security_events
from letta.orm import Base
from letta.orm.security_event import SecurityEvent
from letta.settings import telemetry_settings

THE_NOW = datetime.datetime(2026, 12, 26, 8, tzinfo=datetime.timezone.utc)
A_DAY, AN_HOUR = datetime.timedelta(days=1), datetime.timedelta(hours=1)
the_numbers = itertools.count()


@pytest.fixture
async def the_events(tmp_path, monkeypatch):
    """A database with the tables that a new server gets."""
    an_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/events.db")
    async with an_engine.begin() as a_connection:
        await a_connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr(the_job, "_the_last_run", None)
    yield _TheEvents(async_sessionmaker(an_engine, expire_on_commit=False))
    await an_engine.dispose()


class _TheEvents:
    def __init__(self, the_sessions):
        self.sessions, self._uptime = the_sessions, 5000.0

    async def add(self, *the_ages, times=1):
        """Events that are so many days old. None: without a date."""
        async with self.sessions() as session:
            for an_age in the_ages * times:
                the_id, the_date = f"sevt-{next(the_numbers)}", None if an_age is None else THE_NOW - an_age * A_DAY
                session.add(SecurityEvent(id=the_id, event_type="tool_executed", scope="deployment", created_at=the_date))
                if an_age is None:  # the column fills itself otherwise
                    await session.flush()
                    await session.execute(update(SecurityEvent).where(SecurityEvent.id == the_id).values(created_at=None))
            await session.commit()

    async def ages(self):
        async with self.sessions() as session:
            the_dates = (await session.execute(select(SecurityEvent.created_at))).scalars().all()
        return sorted((None if d is None else round((THE_NOW - d.replace(tzinfo=datetime.timezone.utc)) / A_DAY) for d in the_dates), key=str)

    async def run(self, times=1, start=THE_NOW, every=AN_HOUR, wall_every=None):
        """So many runs. Gives how many events went."""
        the_gone = 0
        for i in range(times):
            self._uptime += every.total_seconds()
            the_counts = await delete_old_security_events(self.sessions, _Moment(start + i * (wall_every or every), self._uptime))
            the_gone += the_counts["events_deleted"]
        return the_gone


@pytest.mark.asyncio
async def test_364_days_stay_and_366_go(the_events):
    await the_events.add(364, 366)
    assert await the_events.run(1) == 0, "the first run after a start deletes nothing"
    assert await the_events.run(24, THE_NOW + AN_HOUR) == 1 and await the_events.ages() == [364]


@pytest.mark.asyncio
async def test_a_clock_that_is_a_year_ahead_from_the_start_on(the_events):
    await the_events.add(400, 397, 395, 300, 1)
    assert await the_events.run(10, THE_NOW + 365 * A_DAY) == 2, "nine hours, so not even four days of events"
    assert await the_events.ages() == [1, 300, 395]


@pytest.mark.asyncio
@pytest.mark.parametrize("the_jump", [365 * A_DAY, -365 * A_DAY, 2 * AN_HOUR, -2 * AN_HOUR])
async def test_a_clock_that_is_changed_while_the_server_runs(the_events, caplog, the_jump):
    await the_events.add(400)
    await the_events.run(1)
    assert await the_events.run(1, THE_NOW + AN_HOUR + the_jump) == 0
    assert "the clock of this server was changed" in caplog.text
    # and from there on it goes on, never past the retention
    the_gone = await the_events.run(1, THE_NOW + 2 * AN_HOUR + the_jump)
    assert the_gone == (0 if the_jump == -365 * A_DAY else 1)


@pytest.mark.asyncio
async def test_a_server_that_starts_again_all_the_time_deletes_nothing(the_events, monkeypatch):
    await the_events.add(400)
    for i in range(48):
        monkeypatch.setattr(the_job, "_the_last_run", None)
        assert await the_events.run(1, THE_NOW + i * AN_HOUR / 2) == 0


@pytest.mark.asyncio
async def test_a_shorter_retention_needs_a_tenth_of_the_time(the_events, monkeypatch):
    """300 days old to 90 days old are 210 days: 21 days of runs."""
    monkeypatch.setattr(telemetry_settings, "security_event_retention_days", 90)
    await the_events.add(300, 299, 105, 60)
    await the_events.run(24 * 19)
    assert await the_events.ages() == [105, 60]
    await the_events.run(24, THE_NOW + 19 * A_DAY)
    assert await the_events.ages() == [60]


@pytest.mark.asyncio
async def test_many_events_go_in_batches(the_events):
    await the_events.add(400, times=2500)
    await the_events.run(1)
    the_counts = await delete_old_security_events(the_events.sessions, _Moment(THE_NOW + AN_HOUR, the_events._uptime + 3600))
    assert the_counts["events_deleted"] == 2500 and the_counts["batches"] == 3 and the_counts["cutoff"].startswith("2025-11-21")


@pytest.mark.asyncio
async def test_an_event_without_a_date_stays_and_stops_nothing(the_events):
    await the_events.add(None, 400)
    assert await the_events.run(3) == 1 and await the_events.ages() == [None]


@pytest.mark.asyncio
async def test_an_empty_log_begins_later(the_events):
    assert await the_events.run(3) == 0
    await the_events.add(400)
    assert await the_events.run(1, THE_NOW + 3 * AN_HOUR) == 0 and await the_events.run(1, THE_NOW + 4 * AN_HOUR) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("breaks", ["the traces", "the events", None])
async def test_the_schedule_runs_both_parts_and_records_only_a_deletion(the_events, monkeypatch, breaks):
    import letta.jobs.provider_trace_retention as the_traces
    from letta.security import audit
    from letta.server import db

    class _TheRegistry:
        async_session = the_events.sessions

    the_parts, the_records = [], []

    async def _the_lock_is_ours():
        return True

    async def _of_the_traces(*args, **kwargs):
        the_parts.append("the traces")
        if breaks == "the traces":
            raise RuntimeError
        return {}

    async def _of_the_events(*args, **kwargs):
        the_parts.append("the events")
        if breaks == "the events":
            raise RuntimeError
        return await delete_old_security_events(the_events.sessions, the_moments.pop(0))

    async def _record(a_logger, **the_fields):
        the_records.append((the_fields["event_type"].value, the_fields["event_data"]))

    the_moments = [_Moment(THE_NOW + i * AN_HOUR, i * 3600.0) for i in range(3)]
    monkeypatch.setattr(db, "db_registry", _TheRegistry())
    monkeypatch.setattr(the_traces, "_renew_sqlite_lock_row", _the_lock_is_ours)
    monkeypatch.setattr(the_traces, "purge_expired_provider_traces_async", _of_the_traces)
    monkeypatch.setattr(the_job, "delete_old_security_events", _of_the_events)
    monkeypatch.setattr(audit, "audit_log", _record)
    await the_events.add(400)
    for _ in range(3):
        await the_traces._run_retention(None)
    assert the_parts == ["the traces", "the events"] * 3
    the_deletions = [the_data for a_type, the_data in the_records if a_type == "security_event_retention"]
    if breaks == "the events":
        assert the_deletions == []
    else:  # three runs, and only one of them deleted something
        assert the_deletions == [{"events_deleted": 1, "cutoff": "2025-11-21T18:00:00+00:00", "retention_days": 365}]
        async with the_events.sessions() as session:
            assert (await session.execute(select(func.count(SecurityEvent.id)))).scalar() == 0


@pytest.mark.parametrize("the_days", [89, 3651])
def test_the_setting_has_limits(the_days):
    from letta.settings import TelemetrySettings

    assert TelemetrySettings().security_event_retention_days == 365
    with pytest.raises(ValueError, match="security_event_retention_days"):
        TelemetrySettings(security_event_retention_days=the_days)
