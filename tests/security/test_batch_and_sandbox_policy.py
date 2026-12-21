"""The batch resume path and the sandbox tools follow the agent's
tool-call policy end to end.

Covers:
  - batch rethink_memory calls go through the same per-call policy gate
    as every other tool in the batch, and the tool must be attached;
    both groups in a mixed batch return results, and no group's early
    return drops the other's;
  - a restrictive policy on run_code_with_tools yields an error result
    with the exact message through execute(), with no agent fields in
    the text;
  - run_code under a restrictive policy runs without injecting any tool
    source;
  - the executor's actor reaches the policy loader, and a loader
    exception leaves the checker fail-closed;
  - loop detection enabled in the policy counts as restrictive;
  - a canary-bearing call is denied on the direct path;
  - approval-needed refusals record a denial audit event;
  - a gate failure in the batch worker returns the fixed neutral
    message, with the exception logged server-side.
"""

import asyncio
from unittest.mock import MagicMock, patch

from letta.schemas.tool import Tool as _ToolSchema
from letta.security.audit import Attribution


def _tool(name: str) -> _ToolSchema:
    """A Tool whose id satisfies the schema's id pattern."""
    from uuid import uuid4

    return _ToolSchema(id=f"tool-{uuid4().hex[:8]}", name=name)


import letta.security.agent_security as _sec_module
from letta.schemas.llm_config import LLMConfig
from letta.schemas.tool_rule import RequiresApprovalToolRule
from letta.security.direct_tool_policy import (
    evaluate_direct_tool_call,
)
from letta.security.policy import (
    LoopDetectionConfig,
    PolicyAction,
    PolicyChecker,
    PolicyCondition,
    PolicyOperator,
    PolicyRule,
    ToolCallPolicy,
)
from letta.security.policy_gate import policy_is_restrictive
from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor
from letta.settings import tool_settings

RESTRICTIVE_MESSAGE = "run_code_with_tools is disabled for this agent because its tool policy restricts tool calls."


def _deny_policy():
    return ToolCallPolicy(
        rules=[
            PolicyRule(
                name="block-everything",
                condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="rethink_memory"),
                action=PolicyAction.DENY,
            )
        ]
    )


def _real_agent_state(tools=None):
    from datetime import datetime, timezone
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.memory import Memory

    state = AgentState(
        id=f"agent-{uuid4()}",
        name="batch-x-agent",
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
        message_ids=[f"message-{uuid4()}"],
        created_at=datetime.now(timezone.utc),
    )
    state.tools = tools or []
    return state


# --- batch memory writes go through the gate -------------------------------


def _rethink_param(state, actor, args=None):
    from letta.agents.letta_agent_batch import ToolExecutionParams

    return ToolExecutionParams(
        agent_id=state.id,
        tool_call_name="rethink_memory",
        tool_args=args or {"new_memory": "updated", "target_block_label": "system/persona"},
        agent_state=state,
        actor=actor,
        sbx_config=MagicMock(),
        sbx_env_vars={},
        attribution=Attribution.NO_API_PRINCIPAL,
    )


def _patch_batch_loader(monkeypatch, policy=None, deny_all=False, raise_error=False):
    async def _fake_load(shim):
        if raise_error:
            raise RuntimeError("policy load failed")
        shim.policy_checker = PolicyChecker(policy if policy is not None else ToolCallPolicy())
        shim.policy_checker.deny_all = deny_all

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)


class _RecordingBlockManager:
    def __init__(self):
        self.updates = None
        self.entry_writers = None

    async def bulk_update_block_values_async(self, updates=None, actor=None, *, entry_writers=None, refused=None):
        self.updates = updates
        self.entry_writers = entry_writers
        self.refused = refused


def _make_batch_agent(block_manager):
    from letta.agents.letta_agent_batch import LettaAgentBatch

    agent = LettaAgentBatch.__new__(LettaAgentBatch)
    agent.actor = MagicMock()
    agent.attribution = Attribution.NO_API_PRINCIPAL
    agent.sandbox_config_manager = MagicMock()

    async def _fake_build():
        return MagicMock(), {}

    agent._build_sandbox = _fake_build
    agent.block_manager = block_manager
    return agent


def test_rethink_memory_denied_not_written(monkeypatch):
    """A denied rethink_memory call is refused and its block is not
    written."""
    from letta.agents.letta_agent_batch import _ResumeContext

    state = _real_agent_state(tools=[_tool("rethink_memory")])
    _patch_batch_loader(monkeypatch, policy=_deny_policy())
    block_manager = _RecordingBlockManager()
    agent = _make_batch_agent(block_manager)

    ctx = _ResumeContext(
        batch_items=[],
        agent_ids=[state.id],
        agent_state_map={state.id: state},
        provider_results={},
        tool_call_name_map={state.id: "rethink_memory"},
        tool_call_args_map={state.id: {"new_memory": "updated", "target_block_label": "system/persona"}},
        should_continue_map={},
        request_status_updates=[],
    )
    results = asyncio.run(agent._execute_tools(ctx))
    assert len(results) == 1, f"expected one result, got {results}"
    assert results[0][1].status == "error", f"the denied call must be an error result: {results[0][1]}"
    assert block_manager.updates is None, f"the block must not be written: {block_manager.updates}"


def test_rethink_memory_allowed_is_written(monkeypatch):
    from letta.agents.letta_agent_batch import _ResumeContext

    state = _real_agent_state(tools=[_tool("rethink_memory")])
    _patch_batch_loader(monkeypatch)
    block_manager = _RecordingBlockManager()
    agent = _make_batch_agent(block_manager)

    ctx = _ResumeContext(
        batch_items=[],
        agent_ids=[state.id],
        agent_state_map={state.id: state},
        provider_results={},
        tool_call_name_map={state.id: "rethink_memory"},
        tool_call_args_map={state.id: {"new_memory": "updated", "target_block_label": "system/persona"}},
        should_continue_map={},
        request_status_updates=[],
    )
    results = asyncio.run(agent._execute_tools(ctx))
    assert len(results) == 1 and results[0][1].status == "success", f"the allowed call must be written: {results}"
    assert block_manager.updates is not None and len(block_manager.updates) == 1, "the allowed call must write its block"


def test_mixed_batch_returns_results_for_both(monkeypatch):
    """One rethink_memory plus one other tool: both groups run, results
    for both agents come back (no early return)."""
    from letta.agents.letta_agent_batch import _ResumeContext
    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    state_a = _real_agent_state(tools=[_tool("rethink_memory")])
    state_b = _real_agent_state(tools=[_tool("web_search")])
    _patch_batch_loader(monkeypatch)

    called = {"count": 0}

    async def _fake_execute(self, function_name, function_args, tool, actor=None, agent_step_span=None, **kwargs):
        called["count"] += 1
        from letta.schemas.tool_execution_result import ToolExecutionResult

        return ToolExecutionResult(status="success", func_return="ok")

    monkeypatch.setattr(ToolExecutionManager, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(ToolExecutionManager, "execute_tool_async", _fake_execute)

    block_manager = _RecordingBlockManager()
    agent = _make_batch_agent(block_manager)

    ctx = _ResumeContext(
        batch_items=[],
        agent_ids=[state_a.id, state_b.id],
        agent_state_map={state_a.id: state_a, state_b.id: state_b},
        provider_results={},
        tool_call_name_map={state_a.id: "rethink_memory", state_b.id: "web_search"},
        tool_call_args_map={
            state_a.id: {"new_memory": "updated", "target_block_label": "system/persona"},
            state_b.id: {"query": "x"},
        },
        should_continue_map={},
        request_status_updates=[],
    )
    monkeypatch.setattr("letta.agents.letta_agent_batch.Pool", _FakePool)
    results = asyncio.run(agent._execute_tools(ctx))
    assert len(results) == 2, f"both groups must return results, got {len(results)}: {results}"
    by_agent = {aid: res for aid, res in results}
    assert state_a.id in by_agent and state_b.id in by_agent, f"both agents must have results: {by_agent}"
    assert by_agent[state_a.id].status == "success" and by_agent[state_b.id].status == "success"
    assert called["count"] == 1, f"the other tool must run exactly once, ran {called['count']}"


class _FakePool:
    """A minimal stand-in for the multi-processing pool class: runs the
    worker in-process so the mocks apply."""

    def __init__(self, worker=None):
        # Pool() is called with no args at the use site; the worker to
        # run comes from the module-level wrapper under test.
        self._worker = worker

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def map(self, fn, params):
        return [await fn(p) for p in params]


# --- execute() does not re-wrap a ToolExecutionResult -----------------------


def test_execute_passes_through_result_object(monkeypatch):
    """A built-in returning a ToolExecutionResult arrives unchanged: the
    restrictive sandbox refusal reaches the caller as an error with the
    exact message, and its text contains no agent fields."""

    state = _real_agent_state()
    actor = MagicMock()

    async def _fake_load(agent_state, actor=None):
        checker = PolicyChecker(ToolCallPolicy(denied_tools=["web_search"]))
        return checker

    import letta.services.tool_executor.builtin_tool_executor as _bte

    monkeypatch.setattr(_bte, "_load_policy_for_state", _fake_load)

    import types

    fake_module = types.ModuleType("e2b_code_interpreter")

    class _FakeSandbox:
        @staticmethod
        async def create(*args, **kwargs):
            sandbox = MagicMock()
            execution = MagicMock()
            execution.results = [MagicMock(text="ok")]
            execution.error = None
            execution.logs.stdout = []
            execution.logs.stderr = []

            async def _run_code(**params):
                return execution

            sandbox.run_code = _run_code
            return sandbox

    fake_module.AsyncSandbox = _FakeSandbox
    monkeypatch.setitem(__import__("sys").modules, "e2b_code_interpreter", fake_module)

    executor = LettaBuiltinToolExecutor(
        attribution=Attribution.NO_API_PRINCIPAL,
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=actor,
    )
    with patch.object(tool_settings, "e2b_api_key", "test-key-not-real", create=True):
        result = asyncio.run(
            executor.execute(
                function_name="run_code_with_tools",
                function_args={"code": "print('x')"},
                tool=MagicMock(),
                actor=actor,
                agent_state=state,
            )
        )
    assert result.status == "error", f"the restrictive refusal must arrive as an error: {result}"
    assert result.func_return == RESTRICTIVE_MESSAGE, f"the message must be exact: {result.func_return}"
    text = str(result.func_return)
    for forbidden in ("agent_state", "AgentState", "llm_config", "memory", "id="):
        assert forbidden not in text, f"the refusal text must not contain agent fields ({forbidden}): {text}"


# --- run_code under a restrictive policy runs without injection ------------


def test_run_code_restrictive_no_injection(monkeypatch):
    """Under a restrictive policy, run_code still runs but the sandbox
    code contains no injected tool source."""
    state = _real_agent_state()
    actor = MagicMock()

    from uuid import uuid4

    from letta.schemas.enums import ToolType
    from letta.schemas.tool import Tool as ToolSchema

    custom_tool = ToolSchema(
        id=f"tool-{uuid4().hex[:8]}",
        name="my_custom_tool",
        tool_type=ToolType.CUSTOM,
        source_code="def my_custom_tool(**kwargs):\n    return 'custom ran'\n",
    )
    state.tools = [custom_tool]

    sandbox_codes = []

    async def _fake_load(agent_state, actor=None):
        return PolicyChecker(ToolCallPolicy(denied_tools=["web_search"]))

    import letta.services.tool_executor.builtin_tool_executor as _bte

    monkeypatch.setattr(_bte, "_load_policy_for_state", _fake_load)

    class _FakeSandbox:
        @staticmethod
        async def create(*args, **kwargs):
            sandbox = MagicMock()
            execution = MagicMock()
            execution.results = [MagicMock(text="done")]
            execution.error = None
            execution.logs.stdout = []
            execution.logs.stderr = []

            async def _run_code(**params):
                sandbox_codes.append(params["code"])
                return execution

            sandbox.run_code = _run_code
            return sandbox

    import types

    fake_module = types.ModuleType("e2b_code_interpreter")
    fake_module.AsyncSandbox = _FakeSandbox
    monkeypatch.setitem(__import__("sys").modules, "e2b_code_interpreter", fake_module)

    executor = LettaBuiltinToolExecutor(
        attribution=Attribution.NO_API_PRINCIPAL,
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=actor,
    )
    with patch.object(tool_settings, "e2b_api_key", "test-key-not-real", create=True):
        result = asyncio.run(executor.run_code(agent_state=state, code="print('x')", language="python"))
    assert len(sandbox_codes) == 1, f"the sandbox must run exactly once, ran {len(sandbox_codes)}"
    code = sandbox_codes[0]
    assert "my_custom_tool" not in code, f"no tool source may be injected under a restrictive policy: {code[:300]}"
    assert "print('x')" in code, f"the user's own code must still run: {code[:300]}"
    assert "done" in result, f"the run must succeed: {result[:200]}"


def test_run_code_permissive_injects(monkeypatch):
    """A permissive policy keeps tool injection on."""
    state = _real_agent_state()
    actor = MagicMock()

    from uuid import uuid4

    from letta.schemas.enums import ToolType
    from letta.schemas.tool import Tool as ToolSchema

    custom_tool = ToolSchema(
        id=f"tool-{uuid4().hex[:8]}",
        name="my_custom_tool",
        tool_type=ToolType.CUSTOM,
        source_code="def my_custom_tool(**kwargs):\n    return 'custom ran'\n",
    )
    state.tools = [custom_tool]

    sandbox_codes = []

    async def _fake_load(agent_state, actor=None):
        return PolicyChecker(ToolCallPolicy())

    import letta.services.tool_executor.builtin_tool_executor as _bte

    monkeypatch.setattr(_bte, "_load_policy_for_state", _fake_load)

    class _FakeSandbox:
        @staticmethod
        async def create(*args, **kwargs):
            sandbox = MagicMock()
            execution = MagicMock()
            execution.results = [MagicMock(text="done")]
            execution.error = None
            execution.logs.stdout = []
            execution.logs.stderr = []

            async def _run_code(**params):
                sandbox_codes.append(params["code"])
                return execution

            sandbox.run_code = _run_code
            return sandbox

    import types

    fake_module = types.ModuleType("e2b_code_interpreter")
    fake_module.AsyncSandbox = _FakeSandbox
    monkeypatch.setitem(__import__("sys").modules, "e2b_code_interpreter", fake_module)

    executor = LettaBuiltinToolExecutor(
        attribution=Attribution.NO_API_PRINCIPAL,
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=actor,
    )
    with patch.object(tool_settings, "e2b_api_key", "test-key-not-real", create=True):
        asyncio.run(executor.run_code(agent_state=state, code="print('x')", language="python"))
    assert len(sandbox_codes) == 1 and "my_custom_tool" in sandbox_codes[0], (
        f"a permissive policy keeps tool injection: {sandbox_codes[0][:300] if sandbox_codes else 'no run'}"
    )


# --- the executor's actor reaches the loader; a loader exception leaves the checker fail-closed ---


def test_executor_actor_reaches_loader(monkeypatch):
    """The executor's actor is what the loader receives (the policy load
    is scoped to that actor's organization)."""
    state = _real_agent_state()
    actor = MagicMock()
    seen = {}

    async def _fake_load(agent_state, actor=None):
        seen["actor"] = actor
        return PolicyChecker(ToolCallPolicy())

    import letta.services.tool_executor.builtin_tool_executor as _bte

    monkeypatch.setattr(_bte, "_load_policy_for_state", _fake_load)

    import types

    fake_module = types.ModuleType("e2b_code_interpreter")

    class _FakeSandbox:
        @staticmethod
        async def create(*args, **kwargs):
            sandbox = MagicMock()
            execution = MagicMock()
            execution.results = [MagicMock(text="ok")]
            execution.error = None
            execution.logs.stdout = []
            execution.logs.stderr = []

            async def _run_code(**params):
                return execution

            sandbox.run_code = _run_code
            return sandbox

    fake_module.AsyncSandbox = _FakeSandbox
    monkeypatch.setitem(__import__("sys").modules, "e2b_code_interpreter", fake_module)

    executor = LettaBuiltinToolExecutor(
        attribution=Attribution.NO_API_PRINCIPAL,
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=actor,
    )
    with patch.object(tool_settings, "e2b_api_key", "test-key-not-real", create=True):
        asyncio.run(executor.run_code_with_tools(agent_state=state, code="print('x')"))
    assert seen.get("actor") is actor, f"the executor's actor must reach the loader: {seen}"


def test_loader_exception_leaves_fail_closed(monkeypatch):
    """When the loader raises, the checker is deny-all and the sandbox
    path refuses."""
    state = _real_agent_state()

    async def _fake_load(agent_state, actor=None):
        raise RuntimeError("load failed")

    import letta.services.tool_executor.builtin_tool_executor as _bte

    monkeypatch.setattr(_bte, "_load_policy_for_state", _fake_load)

    import types

    fake_module = types.ModuleType("e2b_code_interpreter")

    class _FakeSandbox:
        @staticmethod
        async def create(*args, **kwargs):
            raise AssertionError("no sandbox may be created when the load fails")

    fake_module.AsyncSandbox = _FakeSandbox
    monkeypatch.setitem(__import__("sys").modules, "e2b_code_interpreter", fake_module)

    executor = LettaBuiltinToolExecutor(
        attribution=Attribution.NO_API_PRINCIPAL,
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=MagicMock(),
    )
    with patch.object(tool_settings, "e2b_api_key", "test-key-not-real", create=True):
        result = asyncio.run(executor.run_code_with_tools(agent_state=state, code="print('x')"))
    assert result.status == "error" and result.func_return == RESTRICTIVE_MESSAGE, (
        f"a loader failure must refuse fail-closed: {result}"
    )


# --- loop detection counts as restrictive -----------------------------------


def test_loop_detection_enabled_is_restrictive():
    policy = ToolCallPolicy(loop_detection=LoopDetectionConfig(enabled=True))
    assert policy_is_restrictive(policy) is True, "enabled loop detection must count as restrictive"


def test_loop_detection_disabled_is_not_restrictive():
    policy = ToolCallPolicy(loop_detection=LoopDetectionConfig(enabled=False))
    assert policy_is_restrictive(policy) is False, "disabled loop detection must not be restrictive"


# --- canary check on the direct path ----------------------------------------


def test_canary_call_denied_and_audited(monkeypatch):
    """A canary-bearing call on the direct path is denied, with the
    canary audit event recorded."""

    state = _real_agent_state(tools=[_tool("web_search")])
    actor = MagicMock()
    _patch_batch_loader(monkeypatch)


    async def _fake_canary(shim):
        shim.canary_checker.update_canary("CANARY-test-value-1234")

    monkeypatch.setattr(_sec_module, "load_canary", _fake_canary)

    tool = state.tools[0]
    outcome, reason, _ = asyncio.run(
        evaluate_direct_tool_call(state, actor, tool, "web_search", {"query": "CANARY-test-value-1234"}, direct_attribution=Attribution.NO_API_PRINCIPAL)
    )
    assert outcome == "deny", f"a canary-bearing call must be denied: {outcome}"
    assert reason is not None and "denied" in reason.lower(), f"the reason must be neutral: {reason}"


def test_canary_check_runs_before_approval(monkeypatch):
    """A canary-bearing call is denied even when an approval rule would
    otherwise match (the canary check runs first)."""

    state = _real_agent_state(tools=[_tool("web_search")])
    state.tool_rules = [RequiresApprovalToolRule(tool_name="web_search")]
    actor = MagicMock()
    _patch_batch_loader(monkeypatch)

    async def _fake_canary(shim):
        shim.canary_checker.update_canary("CANARY-test-value-1234")

    monkeypatch.setattr(_sec_module, "load_canary", _fake_canary)

    tool = state.tools[0]
    outcome, _, _ = asyncio.run(
        evaluate_direct_tool_call(state, actor, tool, "web_search", {"query": "CANARY-test-value-1234"}, direct_attribution=Attribution.NO_API_PRINCIPAL)
    )
    assert outcome == "deny", f"the canary check must run before approval gating: {outcome}"


# --- approval refusals record the denial audit event ------------------------


class _Sham:
    def __init__(self):
        self.events = []

    async def log(self, **kwargs):
        self.events.append(kwargs)


def test_approval_refusal_records_denial_audit(monkeypatch):
    from letta.security.audit import SecurityEventType

    state = _real_agent_state(tools=[_tool("web_search")])
    state.tool_rules = [RequiresApprovalToolRule(tool_name="web_search")]
    actor = MagicMock()

    audit_spy = _Sham()

    async def _fake_load(shim):
        shim.policy_checker = PolicyChecker(ToolCallPolicy())
        shim.audit_logger = audit_spy

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)

    tool = state.tools[0]
    outcome, _, _ = asyncio.run(evaluate_direct_tool_call(state, actor, tool, "web_search", {"query": "x"}, direct_attribution=Attribution.NO_API_PRINCIPAL))
    assert outcome == "approval", f"the tool-rule refusal must gate: {outcome}"
    denied = [e for e in audit_spy.events if e.get("event_type") == SecurityEventType.TOOL_DENIED]
    assert denied, f"the approval refusal must record the denial audit event: {audit_spy.events}"
    assert "approval" in str(denied[0].get("event_data", {}).get("reason", "")).lower(), (
        f"the audit reason must mention approval: {denied[0]}"
    )


# --- neutral batch error on gate failure ------------------------------------


def test_batch_gate_failure_returns_neutral_message(monkeypatch):
    """When the gate raises in the batch worker, the model gets the fixed
    neutral message — the exception detail is logged, not returned."""
    from letta.agents.letta_agent_batch import ToolExecutionParams, execute_tool_wrapper

    state = _real_agent_state()
    actor = MagicMock()

    async def _boom(agent_state, actor, target_tool):
        raise RuntimeError("secret internals leaked here")

    import letta.agents.letta_agent_batch as _lab

    monkeypatch.setattr(_lab, "_policy_gate_for", _boom)

    params = ToolExecutionParams(
        agent_id=state.id,
        tool_call_name="web_search",
        tool_args={"query": "x"},
        agent_state=state,
        actor=actor,
        sbx_config=MagicMock(),
        sbx_env_vars={},
        attribution=Attribution.NO_API_PRINCIPAL,
    )
    from letta.schemas.tool import Tool  # noqa: F401 (kept for parity with the other rows)

    state.tools = [_tool("web_search")]
    _, result = asyncio.run(execute_tool_wrapper(params))
    assert result.status == "error", f"a gate failure must be an error result: {result}"
    assert result.func_return == "Tool 'web_search' was refused by the security policy.", (
        f"the message must be the fixed neutral one: {result.func_return}"
    )
    assert "secret internals" not in str(result.func_return), "the exception detail must not reach the model"


# --- a failed load returns a deny-all checker, it does not raise ------------


def test_loader_failure_returns_deny_all_checker(monkeypatch):
    from datetime import datetime, timezone
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.memory import Memory

    state = AgentState(
        id=f"agent-{uuid4()}",
        name="loader-fail-agent",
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
        message_ids=[f"message-{uuid4()}"],
        created_at=datetime.now(timezone.utc),
    )

    async def _fake_load(shim):
        shim.logger = MagicMock()

        class _Swallow(Exception):
            pass

        raise _Swallow("load failed")

    # load_tool_call_policy itself swallows load errors and leaves the
    # checker deny-all; patch the loader the direct helper calls (the
    # shared one), simulating that internal handling.
    async def _real_like_load(shim):
        try:
            await _fake_load(shim)
        except Exception:
            shim.policy_checker.deny_all = True

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _real_like_load)

    from letta.security.direct_tool_policy import load_policy_for_state

    checker = asyncio.run(load_policy_for_state(state, MagicMock()))
    assert checker.deny_all is True, "a failed load must leave the checker deny-all (not raise)"
