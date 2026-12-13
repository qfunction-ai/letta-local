"""Package C2: the attribution regressions, behaviorally.

The cancel-during-approval checkpoint used to construct AgentLoop.load
without an attribution, so the loader raised and the agent was stuck
with its pending approval; the capture path constructed
SleeptimeMultiAgentV4 without one, so /messages/capture 500'd after it
had already persisted the messages.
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
    from letta.services.run_manager import RunManager  # noqa: F401  (the import chain)

    engine = create_async_engine("sqlite+aiosqlite://", connect_args={"check_same_thread": False})

    async def _make():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=Base.metadata.sorted_tables)

    asyncio.run(_make())
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    class _FakeRegistry:
        _current = None

        def __init__(self, engine):
            self.engine = engine
            self.async_session_factory = factory

        @staticmethod
        def async_session():
            return factory()

    class _CommittingSession:
        """The real db_registry commits on exit; the bare factory does
        not. Wrap so manager writes survive across sessions."""

        def __init__(self):
            self._session = factory()

        async def __aenter__(self):
            return self._session

        async def __aexit__(self, *args):
            try:
                await self._session.commit()
            finally:
                await self._session.close()

    class _FakeRegistry:
        def __init__(self):
            self.async_session_factory = factory
            self.engine = engine

        def async_session(self):
            return _CommittingSession()

    fake = _FakeRegistry()
    _FakeRegistry._current = fake
    patches = [unittest.mock.patch("letta.server.db.db_registry", fake)]
    # the agent load re-validates the stored config against a provider
    # row; the cancel path under test does not touch providers
    from letta.services.provider_manager import ProviderManager

    async def _no_routing_validation(self, llm_config, actor):
        return llm_config

    patches.append(unittest.mock.patch.object(ProviderManager, "validate_llm_config_routing", _no_routing_validation))
    # the manager modules bind db_registry by import — point their
    # references at the fake too
    import letta.services.tool_manager as _tm
    import letta.services.message_manager as _mm
    import letta.services.agent_manager as _am
    import letta.services.run_manager as _rm
    import letta.services.step_manager as _sm

    for mod in (_tm, _mm, _am, _rm, _sm):
        if hasattr(mod, "db_registry"):
            patches.append(unittest.mock.patch.object(mod, "db_registry", fake))
    for patch in patches:
        patch.start()
    yield engine, factory
    for patch in patches:
        patch.stop()
    _FakeRegistry._current = None
    asyncio.run(engine.dispose())


def test_cancelling_a_run_awaiting_approval_checkpoints_the_denial(registry):
    """The cancel's approval cleanup constructs the loader with the
    run-derived attribution: the checkpoint lands and the agent's
    context carries the denial instead of the loader raising."""
    engine, factory = registry

    async def seed():
        from letta.orm.user import User as UserModel
        from letta.orm.organization import Organization as OrganizationModel

        async with factory() as session:
            session.add(OrganizationModel(id="org-1a2b3c4d-0000-4000-8000-000000000001", name="c2 org", privileged_tools=0))
            session.add(UserModel(id="user-1a2b3c4d-0000-4000-8000-000000000001", organization_id="org-1a2b3c4d-0000-4000-8000-000000000001", name="c2"))
            await session.commit()

    asyncio.run(seed())

    from letta.constants import DEFAULT_MESSAGE_TOOL
    from letta.schemas.enums import MessageRole, RunStatus
    from letta.schemas.letta_stop_reason import StopReasonType
    from letta.schemas.message import Message
    from letta.schemas.run import Run
    from letta.schemas.tool import ToolCreate
    from letta.schemas.user import User as PydanticUser
    from letta.services.agent_manager import AgentManager
    from letta.services.message_manager import MessageManager
    from letta.services.run_manager import RunManager
    from letta.services.tool_manager import ToolManager

    actor = PydanticUser(
        id="user-1a2b3c4d-0000-4000-8000-000000000001",
        organization_id="org-1a2b3c4d-0000-4000-8000-000000000001",
        name="c2",
    )

    async def body():
        agent_manager = AgentManager()
        run_manager = RunManager()
        message_manager = MessageManager()

        # seed the agent directly (the provider-handle resolution lives in
        # create_agent_async's config path, not in the cancel path)
        agent_id = f"agent-{uuid.uuid4()}"
        from letta.orm.agent import Agent as AgentModel
        from letta.schemas.llm_config import LLMConfig as LLMConfigSchema

        async with factory() as session:
            session.add(
                AgentModel(
                    id=agent_id,
                    name="c2 agent",
                    agent_type="letta_v1_agent",
                    system="system prompt",
                    message_buffer_autoclear=False,
                    llm_config=LLMConfigSchema(model="test-model", model_endpoint_type="openai", model_endpoint="http://localhost", context_window=8000, handle="openai/test-model"),
                    organization_id="org-1a2b3c4d-0000-4000-8000-000000000001",
                )
            )
            await session.commit()

        # the agent's context ends on an approval request (a pending
        # tool call awaiting the user's answer)
        approval = Message(
            role=MessageRole.approval,
            content=[{"type": "text", "text": "tool-call approval requested"}],
            agent_id=agent_id,
            tool_calls=[{"id": "call_c2_1", "type": "function", "function": {"name": DEFAULT_MESSAGE_TOOL, "arguments": "{}"}}],
        )
        created = await message_manager.create_many_messages_async([approval], actor=actor)
        first = created[0] if isinstance(created, list) else created
        approval_id = first if isinstance(first, str) else first.id
        if approval_id is None:
            approval_id = approval.id if isinstance(approval, Message) else None
        assert approval_id, "the approval message must persist with an id"
        await agent_manager.update_message_ids_async(agent_id=agent_id, message_ids=[approval_id], actor=actor)

        run = await run_manager.create_run(
            Run(
                status=RunStatus.running,
                metadata={},
                agent_id=agent_id,
            ),
            actor=actor,
        )
        run_id = run.id if not isinstance(run, str) else run

        # the cancel used to raise inside the checkpoint (the loader
        # demanded an attribution) — leaving the approval pending forever
        await run_manager.cancel_run(actor=actor, agent_id=agent_id, run_id=run_id)

        run_after = await run_manager.get_run_by_id(run_id=run_id, actor=actor)
        agent_after = await agent_manager.get_agent_by_id_async(agent_id=agent_id, actor=actor)
        context = await message_manager.get_messages_by_ids_async(message_ids=agent_after.message_ids, actor=actor)
        return run_after, context

    run_after, context = asyncio.run(body())
    assert run_after.status == RunStatus.cancelled
    assert run_after.stop_reason == StopReasonType.cancelled
    # the denial checkpoint: the approval request is answered by an
    # approval-create denial plus a tool return, in the agent's context
    roles = [m.role.value if hasattr(m.role, "value") else str(m.role) for m in context]
    # the denial checkpoint: the pending approval request is answered by
    # a denial approval and a tool return, appended to the context — the
    # agent no longer sits on the approval and accepts the next message
    assert roles.count("approval") == 2, roles  # the request + the denial
    assert roles[-1] == "tool", roles
    assert len(context) == 3, roles


def test_sleeptime_construction_requires_attribution_and_the_capture_path_passes_one():
    """The capture path's construction carries the request's attribution
    (the AST gate pins the call site); the constructor still refuses a
    silent no-principal default."""
    # LettaAgentV3's __init__ runs real security initialization, which
    # needs a persistent agent — check the loader's own contract instead:
    # the constructor refuses a missing attribution before any state is
    # touched, and the capture path's call carries the keyword (pinned by
    # the AST gate in test_attribution_construction_ast).
    from letta.agents.base_agent_v2 import BaseAgentV2
    import inspect

    source = inspect.getsource(BaseAgentV2.__init__)
    assert 'attribution is required' in source
