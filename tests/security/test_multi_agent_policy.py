"""multi-agent tools pass the policy engine.

Through the same V3 tool-execution path as the step-cap proof, the model
stub calls send_message_to_agent_async once:

- With a policy deny rule (tool_name eq that name): the tool executor is
  NEVER called, and the returned tool message is the deny result.
- With no rule: the executor is called once.

Mutation witness: in letta/agents/letta_agent_v3.py, wrapping the
`policy_decisions[tc.id] = await _sec.check_policy(...)` line so it skips
names starting with send_message_to_agent (recording an allow decision
instead) makes the deny-rule run execute the tool — the executor-count
assertion fails.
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
from letta.schemas.step_metrics import StepMetrics
from letta.schemas.user import User

MULTI_AGENT_TOOL = "send_message_to_agent_async"

_SEC_PATCHERS: list = []


@pytest.fixture(autouse=True)
def _nobody_stops_the_runs(monkeypatch):
    """These runs are in no database. A run that isn't there was deleted, and that would end the request to the model."""

    async def _none(the_runs):
        return set()

    monkeypatch.setattr("letta.llm_api.open_requests._the_stopped_of", _none)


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
        name="multi-agent-policy-agent",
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


def _stub_step_infra(agent, executed):
    """Stub DB-touching step infrastructure; the policy path stays real.
    The tool executor is captured into `executed`."""
    agent._refresh_messages = AsyncMock(side_effect=lambda msgs, **kw: msgs)
    agent.client_skills = []
    _hard.init_run_hardening(agent)
    agent._get_valid_tools = AsyncMock(
        return_value=[
            {"name": MULTI_AGENT_TOOL},
            {"name": "web_search"},
        ]
    )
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
        # in_context_messages), so reconstruct from the input MessageCreates.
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

    agent.agent_state.tools = [
        Tool(id=f"tool-{uuid.uuid4()}", name=MULTI_AGENT_TOOL),
        Tool(id=f"tool-{uuid.uuid4()}", name="web_search"),
    ]

    from letta.schemas.tool_execution_result import ToolExecutionResult

    async def _fake_execute_tool(target_tool, tool_args, agent_state, agent_step_span, step_id, **kwargs):
        executed.append(target_tool.name if target_tool else "unknown")
        return ToolExecutionResult(status="success", func_return="sent")

    agent._execute_tool = _fake_execute_tool
    agent.audit_logger = MagicMock()
    agent.audit_logger.log = AsyncMock(return_value=None)
    agent.tool_call_recorder = MagicMock()
    agent.tool_call_recorder.record_tool_call = AsyncMock(return_value=None)
    agent.generate_request_system_prompt = MagicMock(return_value="You are a helpful assistant.")


def _counting_llm_mock(counter):
    """The model stub: one invocation yielding one assistant message that
    calls send_message_to_agent_async. Counts invocations (1 expected)."""
    from letta.schemas.openai.chat_completion_response import ChatCompletionResponse, Choice
    from letta.schemas.usage import LettaUsageStatistics

    def _response():
        tool_call = OpenAIToolCall(
            id=f"call-{uuid.uuid4().hex[:8]}",
            function=OpenAIFunction(name=MULTI_AGENT_TOOL, arguments='{"message": "hi", "other_agent_id": "agent-2"}'),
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
                                "function": {
                                    "name": MULTI_AGENT_TOOL,
                                    "arguments": '{"message": "hi", "other_agent_id": "agent-2"}',
                                },
                            }
                        ],
                    },
                )
            ],
            created=0,
            model="gpt-4o-mini",
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    adapter = MagicMock()
    adapter.supports_token_streaming.return_value = False
    adapter.message_id = f"message-{uuid.uuid4()}"
    adapter.usage = LettaUsageStatistics(completion_tokens=1, prompt_tokens=1, total_tokens=2, step_count=1)

    def _extract(resp):
        msg = resp.choices[0].message
        adapter.tool_calls = list(msg.tool_calls or [])
        adapter.tool_call = adapter.tool_calls[0] if adapter.tool_calls else None
        adapter.content = None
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


async def _run_one_step(agent, counter, deny=False):
    """Drive the public non-streaming step() for exactly one step with the
    multi-agent tool call from the model stub. step() resets the agent
    (_initialize_security creates a fresh PolicyChecker), so the deny rule
    is injected into the loader stub the step actually reads — after the
    reset it installs the rule on the fresh checker, matching what a DB
    policy load would do."""
    agent._initialize_state()
    _hard.init_run_hardening(agent)
    if deny:
        _rule = _deny_rule()

        async def _load_rule(agent_):
            agent_.policy_checker.add_rule(_rule)

        agent_mod = type(agent).__module__
        import importlib

        _sec = importlib.import_module(agent_mod)._sec
        _SEC_PATCHERS.append(patch.object(_sec, "load_tool_call_policy", new=_load_rule))
        _SEC_PATCHERS[-1].start()
    input_messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {"role": "user", "content": [{"type": "text", "text": "ping the other agent"}]},
    ]
    with patch("letta.agents.letta_agent_v3.SimpleLLMRequestAdapter") as adapter_cls:
        adapter_cls.return_value = _counting_llm_mock(counter)
        response = await agent.step(input_messages=input_messages, max_steps=1, run_id=f"run-{uuid.uuid4()}")
    return response


def _deny_rule():
    from letta.security.policy import PolicyCondition, PolicyOperator, PolicyRule

    """The deny rule used by the denial test and injected via the loader
    stub: tool_name equals the multi-agent tool, action deny."""
    return PolicyRule(
        name="block-multi-agent",
        condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value=MULTI_AGENT_TOOL),
        action="deny",
        priority=80,
    )


async def test_multi_agent_tool_denied_by_policy():
    """With a tool_name-eq deny rule: the executor is never called and the
    returned tool message is the deny result."""
    agent = _make_agent()
    executed: list = []
    _stub_step_infra(agent, executed)

    counter = {"calls": 0}
    response = await _run_one_step(agent, counter, deny=True)

    assert counter["calls"] == 1, f"the model stub is called once, got {counter['calls']}"
    assert executed == [], f"the tool executor must NEVER run for a policy-denied call, got {executed}"
    all_text = " ".join(
        str(getattr(m, "content", ""))
        for m in response.messages
    )
    all_text += " " + " ".join(str(getattr(m, "tool_return", "")) for m in response.messages)
    assert "denied by the security policy" in all_text, f"the returned tool message must be the deny result, got: {all_text[:400]}"


async def test_multi_agent_tool_allowed_without_rule():
    """With no policy rule: the executor is called once."""
    agent = _make_agent()
    executed: list = []
    _stub_step_infra(agent, executed)

    counter = {"calls": 0}
    await _run_one_step(agent, counter)

    assert counter["calls"] == 1, f"the model stub is called once, got {counter['calls']}"
    assert executed == [MULTI_AGENT_TOOL], f"the executor must run exactly once for the multi-agent tool, got {executed}"
