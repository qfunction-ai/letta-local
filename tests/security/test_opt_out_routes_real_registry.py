"""The admin opt-out routes against a real registry: the default
organization and user, an app organization, and an agent row in the app
organization — real AgentManager and UserManager, the only stand-in is
the registry. The admin calls with no user id. The assertions: the
routes answer, both override rows are read back, the effect holds
(content_validation_enabled False, the loaded policy's loop detection
off), and each audit event is filed under the agent's organization."""

import asyncio
import unittest.mock
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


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
            unittest.mock.patch("letta.services.provider_manager.db_registry", fake), \
            unittest.mock.patch("letta.services.message_manager.db_registry", fake), \
            unittest.mock.patch("letta.services.passage_manager.db_registry", fake), \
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

    # the baseline: before the opt-out calls the defaults hold —
    # validation on, loop detection on — so the after-asserts cannot
    # pass on defaults
    assert asyncio.run(content_validation_enabled(SimpleNamespace(id=agent_id))) is True
    _baseline_agent = SimpleNamespace(
        agent_id=agent_id,
        actor=SimpleNamespace(id="user-admin", organization_id=app_org_id),
        policy_checker=_CapturingChecker(),
        logger=SimpleNamespace(),
    )
    asyncio.run(load_tool_call_policy(_baseline_agent))
    assert _baseline_agent.policy_checker.policy.loop_detection.enabled is True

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

    async def _log(self, **kw):
        sink.append(kw)

    return _log


def test_the_fallback_keeps_the_stored_rules(registry):
    """A stored policy with its own deny entry, a rule and loop
    detection disabled, and NO admin override row: after
    load_tool_call_policy the deny entry and the rule are still there
    and loop detection is the deployment default (on). With the admin
    row present, the disable holds and the rule is still there."""
    from letta.orm.app_security_managers import AgentSecurityOverrideManager
    from letta.orm.tool_call_policy import ToolCallPolicyModel
    from letta.security.agent_security import load_tool_call_policy
    from letta.security.policy import LoopDetectionConfig, ToolCallPolicy
    from letta.server.db import db_registry

    async def _seeded():
        return await _seed(registry)

    app_org_id, agent_id = asyncio.run(_seeded())

    async def _store_policy():
        policy = ToolCallPolicy(
            denied_tools=["execute_code"],
            rules=[{"name": "block-internal", "action": "deny", "condition": {"field": "tool_args.query", "operator": "matches", "value": "internal"}}],
            loop_detection=LoopDetectionConfig(enabled=False),
            loop_detection_is_default=False,
        )
        async with db_registry.async_session() as session:
            session.add(ToolCallPolicyModel(agent_id=agent_id, organization_id=app_org_id, policy=policy.model_dump()))
            await session.commit()

    asyncio.run(_store_policy())

    import logging

    def _agent():
        return SimpleNamespace(
            agent_id=agent_id,
            actor=SimpleNamespace(id="user-admin", organization_id=app_org_id),
            policy_checker=_CapturingChecker(),
            logger=logging.getLogger("opt-out-test"),
        )

    # no override row: the rules survive, loop detection is the default
    no_row = _agent()
    asyncio.run(load_tool_call_policy(no_row))
    assert no_row.policy_checker.policy.denied_tools == ["execute_code"], "the stored deny entry was dropped"
    assert no_row.policy_checker.policy.rules, "the stored rules were dropped"
    assert getattr(no_row.policy_checker.policy.rules[0], "name", None) == "block-internal"
    assert no_row.policy_checker.policy.loop_detection.enabled is True, "the disable held without an admin row"
    assert no_row.policy_checker.policy.loop_detection_is_default is True

    # with the admin override row: the disable holds, the rules survive
    async def _add_row():
        await AgentSecurityOverrideManager().upsert(
            agent_id=agent_id, kind="loop_detection_off", value={"enabled": False}, set_by="admin"
        )

    asyncio.run(_add_row())
    with_row = _agent()
    asyncio.run(load_tool_call_policy(with_row))
    assert with_row.policy_checker.policy.loop_detection.enabled is False, "the admin disable did not hold"
    assert with_row.policy_checker.policy.denied_tools == ["execute_code"], "the stored deny entry was dropped"
    assert with_row.policy_checker.policy.rules and getattr(with_row.policy_checker.policy.rules[0], "name", None) == "block-internal"
