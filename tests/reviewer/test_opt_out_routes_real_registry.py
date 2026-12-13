"""The admin opt-out routes against a real registry: the default
organization and user, an app organization, and an agent row in the app
organization — real AgentManager and UserManager, the only stand-in is
the registry. The admin calls with no user id. The assertions: the
routes answer, both override rows are read back, the effect holds
(content_validation_enabled False, the loaded policy's loop detection
off), and each audit event is filed under the agent's organization."""

import asyncio
import uuid
import unittest.mock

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
    from letta.orm.agent import Agent  # noqa: F401
    from letta.orm.agent_security_overrides import AgentSecurityOverride, ToolNetworkGrant  # noqa: F401
    from letta.orm.base import Base
    from letta.orm.organization import Organization
    from letta.orm.user import User  # noqa: F401

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)
    return engine


@pytest.fixture()
def registry():
    """Patch the registry everywhere the code binds it: letta.server.db
    (the call-time imports), and the agent/user managers' module-level
    `from letta.server.db import db_registry` bindings."""
    engine = asyncio.run(_make_engine())
    fake = _FakeRegistry(engine)
    _FakeRegistry._current = fake
    with unittest.mock.patch("letta.server.db.db_registry", fake), \
            unittest.mock.patch("letta.services.agent_manager.db_registry", fake), \
            unittest.mock.patch("letta.services.user_manager.db_registry", fake), \
            unittest.mock.patch("letta.security.agent_security.db_registry", fake, create=True):
        yield engine
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


async def _seed(engine):
    """The default organization and user, an app organization, and an
    agent row in the app organization."""
    from letta.orm.agent import Agent
    from letta.orm.organization import Organization
    from letta.orm.user import User
    from letta.services.user_manager import UserManager

    app_org_id = f"org-{uuid.uuid4()}"
    agent_id = f"agent-{uuid.uuid4()}"
    async with async_sessionmaker(engine)() as session:
        session.add_all(
            [
                Organization(id="org-default", name="default", privileged_tools=False),
                Organization(id=app_org_id, name="the app org", privileged_tools=False),
                User(id=UserManager.DEFAULT_USER_ID, name="admin", organization_id="org-default"),
                Agent(id=agent_id, name="the app agent", organization_id=app_org_id, message_buffer_autoclear=False, hidden=False),
            ]
        )
        await session.commit()
    return app_org_id, agent_id


class _AdminRequest:
    def __init__(self):
        self.state = SimpleNamespace(principal=SimpleNamespace(kind="admin", app_id=None, credential_id=None))


class _CapturingChecker:
    """Mimics the real checker's surface: the loaded policy is stored,
    and the default secret rule lands in it."""

    def __init__(self):
        self.policy = None
        self.rules = []

    def update_policy(self, policy):
        self.policy = policy

    def add_rule(self, rule):
        self.rules.append(rule)


def test_the_admin_opt_out_routes_work_for_an_app_org_agent(registry):
    from letta.security.agent_security import content_validation_enabled, load_tool_call_policy
    from letta.server.rest_api.routers.v1 import agent_policies as _ap
    from letta.services.agent_manager import AgentManager
    from letta.services.user_manager import UserManager

    async def _seeded():
        return await _seed(registry)

    app_org_id, agent_id = asyncio.run(_seeded())

    server = SimpleNamespace(user_manager=UserManager(), agent_manager=AgentManager())
    audit_captured = []

    with unittest.mock.patch("letta.security.audit.AuditLogger.log", _recorder(audit_captured)):
        off_v = asyncio.run(_ap.set_content_validation_opt_out(
            agent_id,
            _ap.ContentValidationOptOutRequest(enabled=False),
            _AdminRequest(),
            server,
            SimpleNamespace(actor_id=None),
        ))
        off_l = asyncio.run(_ap.set_loop_detection_opt_out(
            agent_id,
            _ap.LoopDetectionOptOutRequest(enabled=False),
            _AdminRequest(),
            server,
            SimpleNamespace(actor_id=None),
        ))
    assert off_v["enabled"] is False and off_l["enabled"] is False
    assert off_v["agent_id"] == agent_id and off_l["agent_id"] == agent_id

    # the rows are really there, read through the real manager
    from letta.orm.app_security_managers import AgentSecurityOverrideManager

    async def _rows():
        return await AgentSecurityOverrideManager().list_for_agent(agent_id)

    rows = asyncio.run(_rows())
    by_kind = {row.kind: row.value for row in rows}
    assert by_kind.get("content_validation_off") is not None
    assert by_kind.get("loop_detection_off") is not None

    # the effect: validation off for this agent
    assert asyncio.run(content_validation_enabled(SimpleNamespace(id=agent_id))) is False

    # the effect: the loaded policy has loop detection off
    agent_stub = SimpleNamespace(
        agent_id=agent_id,
        actor=SimpleNamespace(id="user-admin", organization_id=app_org_id),
        policy_checker=_CapturingChecker(),
        logger=SimpleNamespace(),
    )
    asyncio.run(load_tool_call_policy(agent_stub))
    assert agent_stub.policy_checker.policy is not None
    assert agent_stub.policy_checker.policy.loop_detection is not None
    assert agent_stub.policy_checker.policy.loop_detection.enabled is False

    # each audit event is filed under the agent's organization
    assert audit_captured, "the audit events are missing"
    assert {kw.get("organization_id") for kw in audit_captured} == {app_org_id}


def _recorder(sink):
    import letta.security.audit as _audit

    async def _log(self, **kw):
        sink.append(kw)

    return _log
