"""the agent stops at max_steps.

Drives LettaAgentV3 with mocks (the test_approval_binding_behavioral
pattern): the model stub returns a tool call on every step and the
tool succeeds, so nothing but the step cap ends the loop.

Both entry points are pinned:
- the non-streaming `step()` path;
- the streaming `stream()` path.

For each: with max_steps=3, the model stub is called exactly 3 times
and the stop reason is `max_steps`.

Mutation witnesses (two, one per path):
`for i in range(max_steps):` -> `range(max_steps + 1)` in
letta/agents/letta_agent_v3.py — the stub count becomes 4 and the
count assertion fails.
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from letta.security.audit import Attribution
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageFunctionToolCall as OpenAIToolCall,
    Function as OpenAIFunction,
)

from letta.agents import agent_hardening as _hard
from letta.agents.letta_agent_v3 import LettaAgentV3
from letta.schemas.agent import AgentState, AgentType
from letta.schemas.block import Block
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.llm_config import LLMConfig
from letta.schemas.memory import Memory
from letta.schemas.message import Message, MessageRole
from letta.schemas.step_metrics import StepMetrics
from letta.schemas.user import User

_SEC_PATCHERS: list = []


@pytest.fixture(autouse=True)
def _restore_sec_loaders():
    yield
    while _SEC_PATCHERS:
        _SEC_PATCHERS.pop().stop()


def _make_agent() -> LettaAgentV3:
    actor = User(
        id=f"user-{uuid.uuid4().hex[:8]}",
        organization_id=f"org-{uuid.uuid4().hex[:8]}",
        name="test-user",
    )
    agent_state = AgentState(
        id=f"agent-{uuid.uuid4()}",
        name="step-cap-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(label="system/persona", value="test persona", limit=500)],
        ),
        system="You are a helpful assistant.",
        tools=[],
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid.uuid4()}"],
    )
    with patch("letta.agents.letta_agent_v3.LLMClient.create", return_value=MagicMock(prepare_request_data=AsyncMock())):
        return LettaAgentV3(agent_state=agent_state, actor=actor, attribution=Attribution.NO_API_PRINCIPAL)


def _system_message(agent_id: str) -> Message:
    from letta.schemas.message import TextContent

    return Message(
        id=f"message-{uuid.uuid4()}",
        role=MessageRole.system,
        content=[TextContent(text="You are a helpful assistant.")],
        agent_id=agent_id,
        model="gpt-4o-mini",
        created_at=datetime.now(timezone.utc),
    )


def _user_message(agent_id: str) -> Message:
    from letta.schemas.message import TextContent

    return Message(
        id=f"message-{uuid.uuid4()}",
        role=MessageRole.user,
        content=[TextContent(text="go")],
        agent_id=agent_id,
        model="gpt-4o-mini",
        created_at=datetime.now(timezone.utc),
    )


def _stub_step_infra(agent) -> None:
    """Stub DB-touching step infrastructure; the step loop stays real."""
    agent._refresh_messages = AsyncMock(side_effect=lambda msgs, **kw: msgs)
    agent.client_skills = []
    _hard.init_run_hardening(agent)
    agent._get_valid_tools = AsyncMock(return_value=[{"name": "web_search"}])
    agent_mod = type(agent).__module__
    import importlib

    _sec = importlib.import_module(agent_mod)._sec
    _SEC_PATCHERS.append(patch.object(_sec, "load_tool_call_policy", new=AsyncMock(return_value=None)))
    _SEC_PATCHERS[-1].start()
    _SEC_PATCHERS.append(patch.object(_sec, "load_canary", new=AsyncMock(return_value=None)))
    _SEC_PATCHERS[-1].start()
    agent.message_manager.create_many_messages_async = AsyncMock(side_effect=lambda msgs, **kw: msgs)
    agent.agent_manager.update_message_ids_async = AsyncMock(return_value=None)
    agent._step_checkpoint_start = AsyncMock(
        return_value=(MagicMock(), MagicMock(), StepMetrics(id=f"step-{uuid.uuid4()}", agent_id=agent.agent_state.id), MagicMock())
    )
    agent.step_manager.get_step_metrics_async = AsyncMock(
        return_value=StepMetrics(id=f"step-{uuid.uuid4()}", agent_id=agent.agent_state.id)
    )
    agent.step_manager.update_step_success_async = AsyncMock(return_value=None)
    agent.step_manager.update_step_resolved_model_async = AsyncMock(return_value=None)
    agent._step_checkpoint_finish = AsyncMock(return_value=(MagicMock(), MagicMock()))
    agent._request_checkpoint_start = MagicMock(return_value=MagicMock())
    agent._request_checkpoint_ttft = MagicMock(return_value=MagicMock())
    agent._request_checkpoint_finish = AsyncMock(return_value=None)
    import letta.agents.letta_agent_v3 as _v3mod

    async def _fake_prepare(input_messages, agent_state, message_manager, actor, run_id, conversation_id=None, **kwargs):
        # step()/stream() reset the agent first (_initialize_state wipes
        # in_context_messages), so reconstruct from the input: the public
        # entry passes MessageCreate dicts (role + content).
        from letta.schemas.message import Message as _Msg, MessageRole as _Role

        prepared = []
        for m in input_messages:
            role = m.get("role", "user") if isinstance(m, dict) else m.role
            content = m.get("content") if isinstance(m, dict) else m.content
            prepared.append(
                _Msg(
                    id=f"message-{uuid.uuid4()}",
                    role=_Role(role),
                    content=content,
                    agent_id=agent_state.id,
                    model="gpt-4o-mini",
                    created_at=datetime.now(timezone.utc),
                )
            )
        return prepared, []

    _SEC_PATCHERS.append(patch.object(_v3mod, "_prepare_in_context_messages_no_persist_async", new=_fake_prepare))
    _SEC_PATCHERS[-1].start()
    import letta.agents.skill_state as _skill_state

    _SEC_PATCHERS.append(patch.object(_skill_state, "parse_and_strip_skill_state", new=lambda *a, **k: None))
    _SEC_PATCHERS[-1].start()

    from letta.schemas.tool import Tool

    agent.agent_state.tools = [Tool(id=f"tool-{uuid.uuid4()}", name="web_search")]

    from letta.schemas.tool_execution_result import ToolExecutionResult as _TER

    async def _fake_execute_tool(target_tool, tool_args, agent_state, agent_step_span, step_id, **kwargs):
        return _TER(status="success", func_return="ok")

    agent._execute_tool = _fake_execute_tool
    # the audit logger (used by policy/tool audit paths) is a stub
    agent.audit_logger = MagicMock()
    agent.audit_logger.log = AsyncMock(return_value=None)

    agent.tool_call_recorder = MagicMock()
    agent.tool_call_recorder.record_tool_call = AsyncMock(return_value=None)
    agent.generate_request_system_prompt = MagicMock(return_value="You are a helpful assistant.")


def _counting_llm_mock(agent, counter):
    """The model stub: every invocation yields one assistant message
    carrying a web_search tool call. Counts invocations."""
    from letta.schemas.openai.chat_completion_response import ChatCompletionResponse, Choice

    def _response():
        tool_call = OpenAIToolCall(
            id=f"call-{uuid.uuid4().hex[:8]}",
            function=OpenAIFunction(name="web_search", arguments='{"query": "x"}'),
            type="function",
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            choices=[
                Choice(
                    finish_reason="tool_calls",
                    index=0,
                    message={
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tool_call.id,
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                            }
                        ],
                    },
                )
            ],
            created=0,
            model="gpt-4o-mini",
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    from letta.schemas.usage import LettaUsageStatistics

    adapter = MagicMock()
    adapter.supports_token_streaming.return_value = False
    adapter.message_id = f"message-{uuid.uuid4()}"
    adapter.usage = LettaUsageStatistics(completion_tokens=1, prompt_tokens=1, total_tokens=2, step_count=1)

    def _extract(resp):
        # mirror SimpleLLMRequestAdapter's post-invocation extraction
        msg = resp.choices[0].message
        adapter.tool_calls = list(msg.tool_calls or [])
        adapter.tool_call = adapter.tool_calls[0] if adapter.tool_calls else None
        adapter.content = ([{"type": "text", "text": msg.content}] if msg.content else None) or None
        adapter.reasoning_content = None
        adapter.logprobs = None
        adapter.chat_completions_response = resp
        adapter.llm_request_finish_timestamp_ns = 0

    async def _invocation(*args, **kwargs):
        counter["calls"] += 1
        resp = _response()
        _extract(resp)
        yield resp
        return

    adapter.invoke_llm = _invocation
    adapter.aclose = AsyncMock(return_value=None)
    return adapter


async def _run_non_streaming(agent, counter):
    messages = [_system_message(agent.agent_state.id), _user_message(agent.agent_state.id)]
    agent.in_context_messages = messages
    # drive the PUBLIC step() with the adapter class patched so the
    # counting stub is what every step uses
    with patch("letta.agents.letta_agent_v3.SimpleLLMRequestAdapter") as adapter_cls:
        adapter_cls.return_value = _counting_llm_mock(agent, counter)
        response = await agent.step(
            input_messages=[m.model_dump(mode="json") for m in messages],
            max_steps=3,
            run_id=f"run-{uuid.uuid4()}",
        )
    return response


async def _run_streaming(agent, counter):
    messages = [_system_message(agent.agent_state.id), _user_message(agent.agent_state.id)]
    agent.in_context_messages = messages
    chunks = []
    with patch("letta.agents.letta_agent_v3.SimpleLLMRequestAdapter") as adapter_cls:
        adapter_cls.return_value = _counting_llm_mock(agent, counter)
        async for chunk in agent.stream(
            input_messages=[m.model_dump(mode="json") for m in messages],
            max_steps=3,
            run_id=f"run-{uuid.uuid4()}",
        ):
            chunks.append(chunk)
    return chunks


async def test_non_streaming_step_stops_at_max_steps():
    """The non-streaming path: max_steps=3 -> exactly 3 model calls and
    stop_reason == max_steps."""
    agent = _make_agent()
    _stub_step_infra(agent)
    counter = {"calls": 0}
    response = await _run_non_streaming(agent, counter)
    assert counter["calls"] == 3, f"the model stub must be called exactly 3 times, got {counter['calls']}"
    assert response.stop_reason is not None and response.stop_reason.stop_reason == "max_steps", (
        f"stop reason must be max_steps, got {response.stop_reason}"
    )


async def test_streaming_stops_at_max_steps():
    """The streaming path: max_steps=3 -> exactly 3 model calls and
    stop_reason == max_steps."""
    agent = _make_agent()
    _stub_step_infra(agent)
    counter = {"calls": 0}
    await _run_streaming(agent, counter)
    assert counter["calls"] == 3, f"the model stub must be called exactly 3 times, got {counter['calls']}"
    assert agent.stop_reason is not None and agent.stop_reason.stop_reason == "max_steps", (
        f"stop reason must be max_steps, got {agent.stop_reason}"
    )
