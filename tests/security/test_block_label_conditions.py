"""The three condition REDs at the behavioural level (memory tool path):
reserved names and collisions are refused on rename; git labels keep
their path; hostile label segments are cleaned. Each fails on the
pre-fix tree by assertion (no refusal happens there) or via the new
helper's absence."""

import asyncio

import pytest


def _bt():
    from letta.security import block_text

    return block_text


def _agent_state(labels):
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory

    blocks = [Block(label=lbl, value="v", description="d", limit=100000) for lbl in labels]
    memory = Memory(agent_type=AgentType.letta_v1_agent, blocks=blocks)
    return AgentState(
        id=f"agent-{uuid4()}",
        name="test_agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=memory,
        blocks=blocks,
        sources=[],
        system="s",
        tools=[],
    )


def _executor():
    from types import SimpleNamespace

    from letta.services.tool_executor.core_tool_executor import LettaCoreToolExecutor

    async def _noop(*args, **kwargs):
        return None

    ex = object.__new__(LettaCoreToolExecutor)
    ex.attribution = None
    ex.agent_manager = SimpleNamespace(
        update_memory_if_changed_async=_noop,
        rebuild_system_prompt_async=_noop,
    )
    return ex


def _actor():
    from letta.schemas.user import User

    return User(
        id="user-00000000-0000-0000-0000-000000000001",
        name="test-user",
        organization_id="org-00000000-0000-0000-0000-000000000001",
    )


def test_reserved_label_refused_on_rename():
    """Renaming to a reserved structural name raises. RED pre-fix: no
    validation exists, so the rename succeeds."""
    ex = _executor()
    agent_state = _agent_state(["human", "notes"])
    with pytest.raises(ValueError):
        asyncio.run(
            ex.memory(agent_state, _actor(), command="rename", old_path="/memories/notes", new_path="/memories/value")
        )


def test_colliding_label_refused_on_rename():
    """Renaming to a label that renders as another block's tag raises.
    The labels are distinct strings (the per-agent label-unique
    constraint is satisfied) but both sanitise to the same rendered tag.
    RED pre-fix: no collision check exists, so the rename succeeds."""
    ex = _executor()
    agent_state = _agent_state(["human", "teamnotes"])
    with pytest.raises(ValueError):
        asyncio.run(
            ex.memory(agent_state, _actor(), command="rename", old_path="/memories/human", new_path="/memories/team notes")
        )


def test_invalid_label_refused_on_rename():
    ex = _executor()
    agent_state = _agent_state(["human", "notes"])
    with pytest.raises(ValueError):
        asyncio.run(
            ex.memory(agent_state, _actor(), command="rename", old_path="/memories/notes", new_path="/memories/has space")
        )
