"""A caller that leaves in the middle of a write must not leave the database locked for everybody else.

SQLite has one writer at a time. A connection that is given up with its transaction still open would keep all others
out until the server starts again.
"""

import asyncio
import random
import sqlite3

import pytest
from sqlalchemy import NullPool, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from letta.server import db


@pytest.mark.asyncio
async def test_a_write_that_is_cancelled_at_any_moment_leaves_no_lock(tmp_path, monkeypatch):
    the_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/a.db", connect_args={"check_same_thread": False}, poolclass=NullPool)
    monkeypatch.setattr(db, "async_session_factory", async_sessionmaker(the_engine, class_=AsyncSession, expire_on_commit=False))
    async with the_engine.begin() as a_connection:
        await a_connection.execute(text("create table t (i int)"))

    async def _write():
        async with db.db_registry.async_session() as session:
            await session.execute(text("select count(*) from t"))
            await session.execute(text("insert into t values (1)"))
            await session.execute(text("update t set i = 2 where i = 1"))

    def _is_free():
        a_connection = sqlite3.connect(tmp_path / "a.db", timeout=1)
        try:
            a_connection.execute("insert into t values (0)")
            a_connection.commit()
            return True
        except sqlite3.OperationalError:
            return False
        finally:
            a_connection.close()

    the_moments, the_first_locked = random.Random(1), None
    for i in range(1500):
        a_task = asyncio.create_task(_write())
        await asyncio.sleep(the_moments.random() * 0.012)
        a_task.cancel()
        await asyncio.wait([a_task])
        if not await asyncio.to_thread(_is_free):
            the_first_locked = i
            break
    await the_engine.dispose()
    assert the_first_locked is None, f"the database is locked after {the_first_locked} writes"
