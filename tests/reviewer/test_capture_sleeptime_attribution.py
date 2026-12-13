"""Package C2: the capture path's attribution regression, behaviorally.

/messages/capture on a sleeptime-group agent used to construct
SleeptimeMultiAgentV4 without the request's attribution: the messages
were already persisted, then the constructor raised — a 500 after a
committed side effect. The route now passes headers.attribution
directly, and the sleeptime agents run.
"""

import asyncio
import types
import unittest.mock
import uuid

import pytest

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker


@pytest.fixture()
def registry():
    from letta.orm.base import Base
    from letta.server import db as dbmod

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _make():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_make())
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    class _CommittingSession:
        """The real db_registry commits on exit."""

        def __init__(self):
            self._session = factory()

        async def __aenter__(self):
            return self._session

        async def __aexit__(self, *args):
            try:
                await self._session.commit()
            finally:
                await self._session.close()

    fake = types.SimpleNamespace(async_session=lambda: _CommittingSession(), async_session_factory=factory)
    patches = [unittest.mock.patch("letta.server.db.db_registry", fake)]
    import letta.services.user_manager as _um
    import letta.services.message_manager as _mm

    for mod in (_um, _mm):
        if hasattr(mod, "db_registry"):
            patches.append(unittest.mock.patch.object(mod, "db_registry", fake))
    for patch in patches:
        patch.start()
    yield engine, factory
    for patch in patches:
        patch.stop()
    asyncio.run(engine.dispose())


def test_capture_on_a_sleeptime_group_agent_runs_the_sleeptime_agents(registry):
    """Capture persists the messages and then runs the sleeptime agents
    with the request's attribution — 200, the run ids from the loop,
    and the loop's response_messages are the persisted ones."""
    engine, factory = registry

    async def seed():
        from letta.orm.user import User as UserModel
        from letta.orm.organization import Organization as OrganizationModel

        async with factory() as session:
            session.add(OrganizationModel(id="org-1a2b3c4d-0000-4000-8000-000000000001", name="capture org", privileged_tools=0))
            session.add(UserModel(id="user-1a2b3c4d-0000-4000-8000-000000000001", organization_id="org-1a2b3c4d-0000-4000-8000-000000000001", name="cap"))
            await session.commit()

    asyncio.run(seed())

    from letta.schemas.user import User as PydanticUser
    from letta.security.audit import Attribution
    from letta.server.rest_api.dependencies import HeaderParams
    from letta.services.message_manager import MessageManager
    from letta.services.user_manager import UserManager

    from letta.schemas.agent import AgentState as AgentStateSchema
    from letta.schemas.llm_config import LLMConfig

    async def _async_of(value):
        return value

    group = types.SimpleNamespace(manager_type="sleeptime", id=f"group-{uuid.uuid4()}")
    agent_state = AgentStateSchema.model_construct(
        id=f"agent-{uuid.uuid4()}",
        name="capture agent",
        agent_type="letta_v1_agent",
        llm_config=LLMConfig(model="test-model", model_endpoint_type="openai", model_endpoint="http://localhost", context_window=8000),
        system="system prompt",
        tools=[],
        tool_rules=[],
        memory=None,
        mcp_clients={},
        multi_agent_group=group,
    )

    actor = PydanticUser(
        id="user-1a2b3c4d-0000-4000-8000-000000000001",
        organization_id="org-1a2b3c4d-0000-4000-8000-000000000001",
        name="cap",
    )
    agent_id = agent_state.id

    class _StubServer:
        user_manager = UserManager()
        message_manager = MessageManager()
        agent_manager = types.SimpleNamespace(
            get_agent_by_id_async=lambda *a, **k: _async_of(agent_state)
        )

    headers = HeaderParams(actor_id=actor.id, attribution=Attribution.NO_API_PRINCIPAL)
    request = types.SimpleNamespace(
        request_messages=[{"role": "user", "content": "capture me"}],
        response_dict={"content": "the assistant reply"},
        model=None,
    )

    # spy on the sleeptime loop: record the constructed instance and the
    # response messages it was handed
    import letta.server.rest_api.routers.v1.agents as agents_router_module

    constructed = {}

    async def _spy_run(self, billing_context=None):
        constructed["instance"] = self
        constructed["response_messages"] = self.response_messages
        return ["run-1"]

    with unittest.mock.patch.object(
        agents_router_module.SleeptimeMultiAgentV4, "run_sleeptime_agents", _spy_run
    ):
        from letta.server.rest_api.routers.v1.agents import capture_messages

        response = asyncio.run(
            capture_messages(agent_id=agent_id, request=request, server=_StubServer(), headers=headers)
        )

    import json

    body = json.loads(response.body)
    assert response.status_code == 200, body
    assert body["success"] is True and body["messages_created"] == 2, body
    assert body["run_ids"] == ["run-1"], body
    # the sleeptime agents actually ran, with the persisted messages
    assert "instance" in constructed, "run_sleeptime_agents was never called"
    assert len(constructed["response_messages"]) == 2
    # the loop was constructed with the request's attribution
    assert constructed["instance"].attribution is Attribution.NO_API_PRINCIPAL
    # and the messages are really persisted
    async def count():
        from sqlalchemy import select

        from letta.orm.message import Message as MessageModel

        async with factory() as session:
            rows = (await session.execute(select(MessageModel).where(MessageModel.agent_id == agent_id))).scalars().all()
            return len(rows)

    assert asyncio.run(count()) == 2
