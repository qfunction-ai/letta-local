"""Batch tool execution applies the agent's tool policy per call.

The batch resume path runs the model-proposed tool calls through
execute_tool_wrapper without evaluating the agent's tool-call policy.
Each call now goes through the same path as the interactive loop: the
same fail-closed policy loader, the same argument canonicalization, and
the same check. deny, require_approval (batch has no approval flow) and
policy-load failure produce an error result naming the policy decision
and the executor never runs; an allowed call runs once with the
canonical arguments.
"""

import asyncio
from unittest.mock import MagicMock

import letta.security.agent_security as _sec_module
from letta.agents.letta_agent_batch import ToolExecutionParams, execute_tool_wrapper
from letta.schemas.user import User
from letta.security.audit import Attribution, SecurityEventType
from letta.security.policy import (
    PolicyAction,
    PolicyChecker,
    PolicyCondition,
    PolicyOperator,
    PolicyRule,
    ToolCallPolicy,
)

TOOL_SCHEMA = {
    "parameters": {
        "properties": {
            "payload": {"type": "object"},
        }
    }
}


class _Sham:
    def __init__(self):
        self.events = []

    async def log(self, **kwargs):
        self.events.append(kwargs)


def _agent_state(tool_rules=None, metadata=None):
    from datetime import datetime, timezone
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory
    from letta.schemas.tool import Tool

    state = AgentState(
        id=f"agent-{uuid4()}",
        name="batch-policy-agent",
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
    state.tools = [Tool(id=f"tool-{uuid4()}", name="web_search", json_schema=TOOL_SCHEMA)]
    state.tool_rules = tool_rules
    state.metadata = metadata if metadata is not None else {}
    return state


def _params(state):
    return ToolExecutionParams(
        agent_id=state.id,
        tool_call_name="web_search",
        tool_args={"payload": '{"inner": "value"}'},
        agent_state=state,
        actor=User(id="user-00000000-0000-0000-0000-000000000001", name="batch-actor"),
        sbx_config=MagicMock(),
        sbx_env_vars={},
        attribution=Attribution.NO_API_PRINCIPAL,
    )


def _patch(monkeypatch, policy=None, deny_all=False, load_error=False):
    """Stub the loader (patched where the gate reads it) and the executor;
    capture the executor call and the audit events."""
    audit_spy = _Sham()
    called = {"count": 0, "args": None}

    async def _fake_load(shim):
        if load_error:
            raise RuntimeError("policy load failed")
        shim.policy_checker = PolicyChecker(policy if policy is not None else ToolCallPolicy())
        shim.policy_checker.deny_all = deny_all
        shim.audit_logger = audit_spy

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)

    async def _fake_execute(self, function_name, function_args, tool, actor=None, agent_step_span=None, **kwargs):
        called["count"] += 1
        called["args"] = function_args
        from letta.schemas.tool_execution_result import ToolExecutionResult

        return ToolExecutionResult(status="success", func_return="ok")

    def _fake_init(self, *args, **kwargs):
        return None

    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    monkeypatch.setattr(ToolExecutionManager, "execute_tool_async", _fake_execute)
    monkeypatch.setattr(ToolExecutionManager, "__init__", _fake_init)
    return called, audit_spy


def _run(monkeypatch, policy=None, deny_all=False, load_error=False, tool_rules=None, metadata=None):
    state = _agent_state(tool_rules=tool_rules, metadata=metadata)
    called, audit_spy = _patch(monkeypatch, policy=policy, deny_all=deny_all, load_error=load_error)
    result = asyncio.run(execute_tool_wrapper(_params(state)))
    return result, called, audit_spy


def _deny_policy():
    return ToolCallPolicy(
        rules=[
            PolicyRule(
                name="block-search",
                condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="web_search"),
                action=PolicyAction.DENY,
            )
        ]
    )


def _approval_policy():
    return ToolCallPolicy(
        rules=[
            PolicyRule(
                name="approve-search",
                condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="web_search"),
                action=PolicyAction.REQUIRE_APPROVAL,
            )
        ]
    )


def test_deny_returns_error_and_executor_not_called(monkeypatch):
    result, called, audit_spy = _run(monkeypatch, policy=_deny_policy())
    assert result[1].status == "error", f"expected an error result, got: {result[1]}"
    assert "denied by the security policy" in str(result[1].func_return), f"message must name the denial: {result[1].func_return}"
    assert called["count"] == 0, f"the executor must not run for a denied call, ran {called['count']} times"
    denied = [e for e in audit_spy.events if e.get("event_type") == SecurityEventType.TOOL_DENIED]
    assert denied, "the denial must record a TOOL_DENIED audit event"


def test_require_approval_returns_error_and_executor_not_called(monkeypatch):
    result, called, _ = _run(monkeypatch, policy=_approval_policy())
    assert result[1].status == "error", f"expected an error result, got: {result[1]}"
    assert "approval" in str(result[1].func_return).lower(), f"message must mention approval: {result[1].func_return}"
    assert called["count"] == 0, "the executor must not run for an approval-gated call"


def test_load_failure_returns_error_and_executor_not_called(monkeypatch):
    result, called, _ = _run(monkeypatch, load_error=True)
    assert result[1].status == "error", f"expected an error result (fail-closed), got: {result[1]}"
    assert called["count"] == 0, "the executor must not run when the policy cannot be loaded"


def test_allow_runs_once_with_canonical_args(monkeypatch):
    result, called, _ = _run(monkeypatch)
    assert result[1].status == "success", f"an allowed call must run: {result[1]}"
    assert called["count"] == 1, f"the executor must run exactly once, ran {called['count']} times"
    assert called["args"] == {"payload": {"inner": "value"}}, (
        f"executed args must be canonical (stringified JSON decoded): {called['args']}"
    )


class _TRRequiresApproval:
    type = "requires_approval"
    tool_name = "web_search"


def test_requires_approval_tool_rule_returns_error(monkeypatch):
    """A requires_approval tool rule gates the batch path exactly like a
    policy require_approval match — the tool does not run."""
    result, called, _ = _run(monkeypatch, tool_rules=[_TRRequiresApproval()])
    assert result[1].status == "error", f"expected an error result, got: {result[1]}"
    assert "approval" in str(result[1].func_return).lower(), f"message must mention approval: {result[1].func_return}"
    assert called["count"] == 0, "the executor must not run for an approval-gated tool rule"


class _BadValidator:
    """An argument validator that rejects everything (proves the opt-in
    flag is honored on the batch path)."""

    @staticmethod
    def validate_tool_args(tool_name, args, schema):
        return "argument rejected by test validator"


def test_opted_in_argument_validation_refuses(monkeypatch):
    """Argument validation runs by default (metadata no longer
    decides); under arg_validation_mode=deny a rejected argument is
    refused."""
    from letta.settings import settings

    monkeypatch.setattr(settings, "arg_validation_mode", "deny")
    import letta.security.tool_arg_validator as _tav

    monkeypatch.setattr(_tav, "validate_tool_args", _BadValidator.validate_tool_args, raising=False)
    result, called, _ = _run(monkeypatch, metadata={"enable_content_validation": True})
    assert result[1].status == "error", f"expected an error result, got: {result[1]}"
    assert called["count"] == 0, "the executor must not run when argument validation rejects the call"
