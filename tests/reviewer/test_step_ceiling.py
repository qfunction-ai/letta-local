"""The server-side step ceiling.

clamp_max_steps(requested) clamps a requested step count at every agent
step-loop entry, before the loop: None or below 1 -> the default (50), or
the ceiling if it is lower; a value above settings.max_steps_ceiling ->
the ceiling (one INFO log naming the requested and the applied value);
otherwise unchanged. The batch runner clamps its self.max_steps at
construction.

Static: every `for ... in range(<name>)` where the name contains
max_steps, in letta/agents/ and letta/groups/, sits in a function body
that calls clamp_max_steps before the loop — any new unclamped loop fails
this test. (The groups' max_turns loops don't match: their loop variable
name contains max_turns; each turn's agent step is clamped instead. The
batch runner has no range loop — its attribute form is covered by its own
assertion below.)
"""

import pathlib
import re
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from letta.security.audit import Attribution

from letta.helpers.step_ceiling import clamp_max_steps
from letta.settings import Settings

ROOT = pathlib.Path(__file__).resolve().parents[2]
WITNESS = ROOT / "scripts/smoke/backup_witness.sh"  # noqa: F841  (anchor for reviewers skimming the file list)


# ---- helper units ----


def test_none_and_below_one_use_the_default():
    assert clamp_max_steps(None) == 50
    assert clamp_max_steps(0) == 50
    assert clamp_max_steps(-5) == 50


def test_values_within_the_ceiling_pass_through():
    assert clamp_max_steps(1) == 1
    assert clamp_max_steps(10) == 10
    assert clamp_max_steps(50) == 50


def test_values_above_the_default_ceiling_are_clamped_with_an_info_log(caplog):
    with caplog.at_level("INFO"):
        applied = clamp_max_steps(500)
    assert applied == 50
    assert "500" in caplog.text and "50" in caplog.text, caplog.text


def test_a_lower_ceiling_is_honoured(caplog):
    s = Settings(max_steps_ceiling=3)
    with patch("letta.settings.settings", s):
        with caplog.at_level("INFO"):
            assert clamp_max_steps(500) == 3
            assert clamp_max_steps(2) == 2
            assert clamp_max_steps(None) == 3
            assert clamp_max_steps(0) == 3
            assert clamp_max_steps(-5) == 3
    assert "500" in caplog.text and "3" in caplog.text, caplog.text


def test_the_default_never_exceeds_a_lower_ceiling():
    """None/0/negative use the default (50) — or the ceiling when it is
    lower, so a request without a step count cannot run past a low
    ceiling."""
    s = Settings(max_steps_ceiling=3)
    with patch("letta.settings.settings", s):
        assert clamp_max_steps(None) == 3
        assert clamp_max_steps(0) == 3
        assert clamp_max_steps(-5) == 3
    assert clamp_max_steps(None) == 50
    assert clamp_max_steps(0) == 50


def test_the_ceiling_setting_must_be_at_least_one():
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        Settings(max_steps_ceiling=0)
    assert Settings(max_steps_ceiling=1).max_steps_ceiling == 1
    assert Settings().max_steps_ceiling == 50


# ---- static: every range(max_steps...) loop is preceded by a clamp call ----


def _enclosing_function_clamps(source: str, loop_char_index: int) -> bool:
    """True when the function body holding the loop calls clamp_max_steps
    anywhere between the enclosing def and the loop."""
    body = source[:loop_char_index]
    def_matches = list(re.finditer(r"^(\s*)def\s+\w+", body, re.M))
    start = def_matches[-1].start() if def_matches else 0
    return "clamp_max_steps(" in body[start:]


def test_every_max_steps_range_loop_is_clamped():
    bad = []
    for directory in ("letta/agents", "letta/groups"):
        for path in sorted((ROOT / directory).glob("*.py")):
            source = path.read_text()
            for match in re.finditer(r"for\s+\w+\s+in\s+range\(([A-Za-z_][A-Za-z0-9_.]*)\)", source):
                loop_var = match.group(1)
                if "max_steps" not in loop_var:
                    continue
                loop_line = source[: match.start()].count("\n") + 1
                if not _enclosing_function_clamps(source, match.start()):
                    bad.append(f"{path.relative_to(ROOT)}:{loop_line} range({loop_var}) without a clamp_max_steps call before it")
    assert not bad, "unclamped step loops found:\n" + "\n".join(bad)


def test_a_new_unclamped_loop_fails_the_grep_test(tmp_path):
    """The static test's own witness: an unclamped range(max_steps) loop in a
    temp copy of an agents file is detected."""

    probe = tmp_path / "probe_agent.py"
    probe.write_text(
        "def step(self, max_steps=50):\n"
        "    for i in range(max_steps):\n"
        "        pass\n"
    )
    source = probe.read_text()
    match = re.search(r"for\s+\w+\s+in\s+range\((max_steps)\)", source)
    assert match, "the probe must contain the loop"
    assert not _enclosing_function_clamps(source, match.start()), (
        "the unclamped probe loop must be detected as unclamped"
    )
    clamped = probe.read_text().replace(
        "def step(self, max_steps=50):",
        "def step(self, max_steps=50):\n    from letta.helpers.step_ceiling import clamp_max_steps\n    max_steps = clamp_max_steps(max_steps)",
    )
    match2 = re.search(r"for\s+\w+\s+in\s+range\((max_steps)\)", clamped)
    assert _enclosing_function_clamps(clamped, match2.start()), "the clamped probe loop must pass"


def test_the_batch_runner_clamps_at_construction():
    source = (ROOT / "letta/agents/letta_agent_batch.py").read_text()
    assignment = re.search(r"self\.max_steps\s*=\s*(.+)", source)
    assert assignment, "the batch runner must assign self.max_steps"
    assert "clamp_max_steps(" in assignment.group(1), "the batch runner's self.max_steps must be clamped at construction"


# ---- real-loop clamp tests (v3 first; v1/v2/voice below) ----

_SEC_PATCHERS: list = []


@pytest.fixture(autouse=True)
def _restore_sec_loaders():
    yield
    while _SEC_PATCHERS:
        _SEC_PATCHERS.pop().stop()


def _make_actor():
    from letta.schemas.user import User

    return User(id=f"user-{uuid.uuid4().hex[:8]}", organization_id=f"org-{uuid.uuid4().hex[:8]}", name="test-user")


def _make_agent_state_stub(agent_type=None):
    """An agent_state for v1-style agents whose constructor does not take one."""
    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory

    return AgentState(
        id=f"agent-{uuid.uuid4()}",
        name="step-ceiling-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(agent_type=AgentType.letta_v1_agent, blocks=[Block(label="system/persona", value="test persona", limit=500)]),
        system="You are a helpful assistant.",
        tools=[],
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid.uuid4()}"],
    )


def _make_agent_state(agent_type):
    from letta.schemas.agent import AgentState
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory

    return AgentState(
        id=f"agent-{uuid.uuid4()}",
        name="step-ceiling-agent",
        agent_type=agent_type,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(agent_type=agent_type, blocks=[Block(label="system/persona", value="test persona", limit=500)]),
        system="You are a helpful assistant.",
        tools=[],
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid.uuid4()}"],
    )


def _messages(agent_id):
    from datetime import datetime, timezone

    from letta.schemas.message import Message, MessageRole, TextContent

    return [
        Message(
            id=f"message-{uuid.uuid4()}",
            role=MessageRole.system,
            content=[TextContent(text="You are a helpful assistant.")],
            agent_id=agent_id,
            model="gpt-4o-mini",
            created_at=datetime.now(timezone.utc),
        ),
        Message(
            id=f"message-{uuid.uuid4()}",
            role=MessageRole.user,
            content=[TextContent(text="go")],
            agent_id=agent_id,
            model="gpt-4o-mini",
            created_at=datetime.now(timezone.utc),
        ),
    ]


def _stub_step_infra(agent, module_name):
    """Stub DB-touching step infrastructure; the step loop stays real."""
    from letta.agents import agent_hardening as _hard
    from letta.schemas.step_metrics import StepMetrics

    # v1-style agents have no agent_state until step() fetches it; give them
    # one up front (init_run_hardening and the loops read it) and make the
    # manager hand back the same state
    if not hasattr(agent, "agent_state") or agent.agent_state is None:
        agent.agent_state = _make_agent_state_stub()
    if hasattr(agent, "agent_manager") and agent.agent_manager is not None:
        agent.agent_manager.get_agent_by_id_async = AsyncMock(return_value=agent.agent_state)
    agent._refresh_messages = AsyncMock(side_effect=lambda msgs, **kw: msgs)
    agent.client_skills = []
    _hard.init_run_hardening(agent)
    agent._get_valid_tools = AsyncMock(return_value=[{"name": "web_search"}])
    agent_mod = type(agent).__module__
    import importlib

    mod = importlib.import_module(agent_mod)
    if hasattr(mod, "_sec"):
        _sec = mod._sec
        _SEC_PATCHERS.append(patch.object(_sec, "load_tool_call_policy", new=AsyncMock(return_value=None)))
        _SEC_PATCHERS[-1].start()
        _SEC_PATCHERS.append(patch.object(_sec, "load_canary", new=AsyncMock(return_value=None)))
        _SEC_PATCHERS[-1].start()
    agent.message_manager.create_many_messages_async = AsyncMock(side_effect=lambda msgs, **kw: msgs)
    agent.message_manager.get_messages_by_ids_async = AsyncMock(side_effect=lambda **kw: agent.in_context_messages if hasattr(agent, "in_context_messages") else [])
    agent.message_manager.size_async = AsyncMock(return_value=2)
    agent.passage_manager.agent_passage_size_async = AsyncMock(return_value=0)
    if hasattr(agent, "agent_manager") and agent.agent_manager is not None:
        agent.agent_manager.refresh_memory_async = AsyncMock(side_effect=lambda agent_state, actor, **kw: agent_state)

    # voice rebuilds memory each loop; that path reads the default archive
    archive = MagicMock()
    archive.id = f"archive-{uuid.uuid4()}"
    from letta.services.archive_manager import ArchiveManager

    _SEC_PATCHERS.append(patch.object(ArchiveManager, "get_default_archive_for_agent_async", new=AsyncMock(return_value=None)))
    _SEC_PATCHERS[-1].start()
    agent.agent_manager.update_message_ids_async = AsyncMock(return_value=None)
    if hasattr(agent, "step_manager"):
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
    mod = importlib.import_module(module_name)
    if hasattr(mod, "_prepare_in_context_messages_no_persist_async"):
        async def _fake_prepare(input_messages, agent_state, message_manager, actor, run_id=None, conversation_id=None, **kwargs):
            from datetime import datetime, timezone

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

        _SEC_PATCHERS.append(patch.object(mod, "_prepare_in_context_messages_no_persist_async", new=_fake_prepare))
        _SEC_PATCHERS[-1].start()
    import letta.agents.skill_state as _skill_state

    _SEC_PATCHERS.append(patch.object(_skill_state, "parse_and_strip_skill_state", new=lambda *a, **k: None))
    _SEC_PATCHERS[-1].start()

    from letta.schemas.tool import Tool

    agent.agent_state.tools = [
        Tool(
            id=f"tool-{uuid.uuid4()}",
            name="web_search",
            json_schema={"name": "web_search", "description": "search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
        )
    ]
    agent._execute_tool = AsyncMock(return_value=MagicMock(status="success", func_return="ok"))
    agent.audit_logger = MagicMock()
    agent.audit_logger.log = AsyncMock(return_value=None)
    agent.tool_call_recorder = MagicMock()
    agent.tool_call_recorder.record_tool_call = AsyncMock(return_value=None)
    agent.generate_request_system_prompt = MagicMock(return_value="You are a helpful assistant.")


def _counting_adapter(agent, counter):
    """The model stub: every invocation yields one assistant message with a
    web_search tool call. Counts invocations."""
    from letta.schemas.openai.chat_completion_response import ChatCompletionResponse, Choice
    from letta.schemas.usage import LettaUsageStatistics

    def _response():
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
                                "id": f"call-{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "x", "request_heartbeat": true}'},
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


async def _run_v3(agent, counter, max_steps):

    msgs = _messages(agent.agent_state.id)
    agent.in_context_messages = msgs
    with patch("letta.agents.letta_agent_v3.SimpleLLMRequestAdapter") as adapter_cls:
        adapter_cls.return_value = _counting_adapter(agent, counter)
        return await agent.step(
            input_messages=[m.model_dump(mode="json") for m in msgs],
            max_steps=max_steps,
            run_id=f"run-{uuid.uuid4()}",
        )


async def test_v3_loop_clamps_a_500_step_request_with_a_low_ceiling():
    """max_steps=500 with LETTA_MAX_STEPS_CEILING=3: at most 3 model calls
    and the stop reason is max_steps."""
    from letta.agents.letta_agent_v3 import LettaAgentV3
    from letta.schemas.agent import AgentType

    s = Settings(max_steps_ceiling=3)
    with patch("letta.settings.settings", s):
        agent = LettaAgentV3(agent_state=_make_agent_state(AgentType.letta_v1_agent), actor=_make_actor(), attribution=Attribution.NO_API_PRINCIPAL)
        _stub_step_infra(agent, "letta.agents.letta_agent_v3")
        counter = {"calls": 0}
        response = await _run_v3(agent, counter, 500)
    assert counter["calls"] <= 3, f"the loop must run at most the ceiling, ran {counter['calls']}"
    assert counter["calls"] == 3, counter["calls"]
    assert response.stop_reason is not None and response.stop_reason.stop_reason == "max_steps", response.stop_reason


async def test_v3_loop_clamps_a_500_step_request_at_the_default_ceiling():
    """max_steps=500 with the default ceiling (50): at most 50 model calls
    and the stop reason is max_steps."""
    from letta.agents.letta_agent_v3 import LettaAgentV3
    from letta.schemas.agent import AgentType

    agent = LettaAgentV3(agent_state=_make_agent_state(AgentType.letta_v1_agent), actor=_make_actor(), attribution=Attribution.NO_API_PRINCIPAL)
    _stub_step_infra(agent, "letta.agents.letta_agent_v3")
    counter = {"calls": 0}
    response = await _run_v3(agent, counter, 500)
    assert counter["calls"] <= 50, f"the loop must run at most the ceiling, ran {counter['calls']}"
    assert response.stop_reason is not None and response.stop_reason.stop_reason == "max_steps", response.stop_reason


async def test_v3_stream_clamps_a_500_step_request_with_a_low_ceiling():
    from letta.agents.letta_agent_v3 import LettaAgentV3
    from letta.schemas.agent import AgentType

    s = Settings(max_steps_ceiling=3)
    with patch("letta.settings.settings", s):
        agent = LettaAgentV3(agent_state=_make_agent_state(AgentType.letta_v1_agent), actor=_make_actor(), attribution=Attribution.NO_API_PRINCIPAL)
        _stub_step_infra(agent, "letta.agents.letta_agent_v3")
        counter = {"calls": 0}
        msgs = _messages(agent.agent_state.id)
        agent.in_context_messages = msgs
        with patch("letta.agents.letta_agent_v3.SimpleLLMRequestAdapter") as adapter_cls:
            adapter_cls.return_value = _counting_adapter(agent, counter)
            async for _ in agent.stream(
                input_messages=[m.model_dump(mode="json") for m in msgs],
                max_steps=500,
                run_id=f"run-{uuid.uuid4()}",
            ):
                pass
    assert counter["calls"] <= 3 and counter["calls"] == 3, counter["calls"]
    assert agent.stop_reason is not None and agent.stop_reason.stop_reason == "max_steps", agent.stop_reason


async def test_v2_loop_clamps_a_500_step_request_with_a_low_ceiling():
    from letta.agents.letta_agent_v2 import LettaAgentV2
    from letta.schemas.agent import AgentType

    s = Settings(max_steps_ceiling=3)
    with patch("letta.settings.settings", s):
        agent = LettaAgentV2(agent_state=_make_agent_state(AgentType.letta_v1_agent), actor=_make_actor(), attribution=Attribution.NO_API_PRINCIPAL)
        _stub_step_infra(agent, "letta.agents.letta_agent_v2")
        counter = {"calls": 0}
        msgs = _messages(agent.agent_state.id)
        agent.in_context_messages = msgs
        with patch("letta.agents.letta_agent_v2.LettaLLMRequestAdapter") as adapter_cls:
            adapter_cls.return_value = _counting_adapter(agent, counter)
            await agent.step(
                input_messages=[m.model_dump(mode="json") for m in msgs],
                max_steps=500,
                run_id=f"run-{uuid.uuid4()}",
            )
    assert counter["calls"] <= 3 and counter["calls"] == 3, counter["calls"]
    assert agent.stop_reason is not None and agent.stop_reason.stop_reason == "max_steps", agent.stop_reason


async def test_v1_loop_clamps_a_500_step_request_with_a_low_ceiling():
    from letta.agents.letta_agent import LettaAgent
    from letta.schemas.openai.chat_completion_response import ChatCompletionResponse, Choice

    s = Settings(max_steps_ceiling=3)
    with patch("letta.settings.settings", s):
        agent = LettaAgent(
            agent_id=f"agent-{uuid.uuid4()}",
            message_manager=MagicMock(),
            agent_manager=MagicMock(),
            block_manager=MagicMock(),
            job_manager=MagicMock(),
            passage_manager=MagicMock(),
            actor=_make_actor(),
            attribution=Attribution.NO_API_PRINCIPAL,
        )
        _stub_step_infra(agent, "letta.agents.letta_agent")
        agent.recorder = MagicMock()
        agent.recorder.on_llm_response = MagicMock(return_value=None)
        agent.recorder.on_context_composed = MagicMock(return_value=None)
        agent.token_budget = MagicMock()
        agent.token_budget.check = MagicMock(return_value=MagicMock(exceeded=False, reason="ok"))

        def _response():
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
                                    "id": f"call-{uuid.uuid4().hex[:8]}",
                                    "type": "function",
                                    "function": {"name": "web_search", "arguments": '{"query": "x", "request_heartbeat": true}'},
                                }
                            ],
                        },
                    )
                ],
                created=0,
                model="gpt-4o-mini",
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            )

        counter = {"calls": 0}
        response_obj = _response()

        async def _fake_build_and_request(current, new, agent_state, llm_client, tool_rules_solver, agent_step_span, step_metrics, run_id=None):
            counter["calls"] += 1
            return {}, response_obj, current, new, ["web_search"]

        agent._build_and_request_from_llm = _fake_build_and_request
        client = MagicMock()
        client.set_telemetry_context = MagicMock(return_value=None)
        client.convert_response_to_chat_completion = AsyncMock(return_value=response_obj)
        msgs = _messages(agent.agent_state.id)
        agent.in_context_messages = msgs
        with patch("letta.agents.letta_agent.LLMClient.create", return_value=client):
            await agent.step(
                input_messages=[m.model_dump(mode="json") for m in msgs],
                max_steps=500,
                run_id=f"run-{uuid.uuid4()}",
            )
    assert counter["calls"] <= 3 and counter["calls"] == 3, counter["calls"]


async def test_batch_runner_clamps_self_max_steps():
    """The batch runner's attribute form: self.max_steps at construction is
    clamped (with a low ceiling, 500 -> 3)."""
    from letta.agents.letta_agent_batch import LettaAgentBatch

    s = Settings(max_steps_ceiling=3)
    with patch("letta.settings.settings", s):
        agent = LettaAgentBatch(
            message_manager=MagicMock(),
            agent_manager=MagicMock(),
            block_manager=MagicMock(),
            passage_manager=MagicMock(),
            batch_manager=MagicMock(),
            sandbox_config_manager=MagicMock(),
            job_manager=MagicMock(),
            actor=_make_actor(),
            max_steps=500,
        )
    assert agent.max_steps == 3, agent.max_steps
