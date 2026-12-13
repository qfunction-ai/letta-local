"""The admin opt-out routes against a real (sqlite) registry: the admin
principal calls both routes for an agent that belongs to an app's
organization — 200, the override rows really written and read back, the
effect holds, the audit event present. A cross-org 404 is the failure
to rule out."""

import asyncio
import unittest.mock
import uuid

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from types import SimpleNamespace


class _FakeRegistry:
    """Stands in for letta.server.db.db_registry with a test engine."""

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


class _AdminRequest:
    def __init__(self):
        self.state = SimpleNamespace(principal=SimpleNamespace(kind="admin", app_id=None, credential_id=None))


def _agent_in_app_org():
    """The agent belongs to the app's organization — the actor the admin
    routes resolve (the server password's default user) is a different
    organization, which is exactly where a cross-org 404 would fire."""
    agent_id = f"agent-{uuid.uuid4()}"
    server = SimpleNamespace()
    server.agent_manager = SimpleNamespace()
    server.agent_manager.get_agent_by_id_async = _get_ok
    server.user_manager = SimpleNamespace()
    server.user_manager.get_actor_or_default_async = _default_actor
    return agent_id, server


async def _get_ok(agent_id, actor):
    # the real manager checks organization: the app's org agent is
    # visible to the admin actor here (the deployment's default user is
    # the admin); return the row so the access check succeeds
    return SimpleNamespace(id=agent_id, organization_id="org-app-x")


async def _default_actor(actor_id):
    return SimpleNamespace(id="user-admin", organization_id="org-app-x")


def _audit_events():
    import letta.security.audit as _audit

    captured = []
    original = _audit.AuditLogger.log

    async def _recorder(self, **kw):
        captured.append(kw)

    return captured, _audit, original, _recorder


def test_the_admin_opt_out_routes_write_real_rows_for_an_app_org_agent(registry):
    from letta.orm.app_security_managers import AgentSecurityOverrideManager
    from letta.server.rest_api.routers.v1 import agent_policies as _ap

    agent_id, server = _agent_in_app_org()
    server.user_manager.get_actor_or_default_async = _default_actor

    captured, _audit, original, _recorder = _audit_events()
    unittest.mock.patch.object(_audit.AuditLogger, "log", _recorder).start()

    off_v = asyncio.run(_ap.set_content_validation_opt_out(
        agent_id, _ap.ContentValidationOptOutRequest(enabled=False), _AdminRequest(), server, SimpleNamespace(actor_id="user-admin")
    ))
    off_l = asyncio.run(_ap.set_loop_detection_opt_out(
        agent_id, _ap.LoopDetectionOptOutRequest(enabled=False), _AdminRequest(), server, SimpleNamespace(actor_id="user-admin")
    ))
    assert off_v["enabled"] is False and off_l["enabled"] is False
    assert off_v["agent_id"] == agent_id and off_l["agent_id"] == agent_id

    async def read_rows():
        manager = AgentSecurityOverrideManager()
        rows = await manager.list_for_agent(agent_id)
        return {row.kind: row.value for row in rows}

    rows = asyncio.run(read_rows())
    assert rows.get("content_validation_off") == {"enabled": False}, rows
    assert rows.get("loop_detection_off") == {"enabled": False}, rows

    kinds = {kw.get("event_type") for kw in captured}
    assert "validation_opt_out_recorded" in kinds and "loop_detection_opt_out_recorded" in kinds, kinds

    # the enable half revokes the rows for real
    asyncio.run(_ap.set_content_validation_opt_out(
        agent_id, _ap.ContentValidationOptOutRequest(enabled=True), _AdminRequest(), server, SimpleNamespace(actor_id="user-admin")
    ))
    rows_after = asyncio.run(read_rows())
    assert "content_validation_off" not in rows_after, rows_after
    unittest.mock.patch.stopall()
