"""run_code_with_tools respects the agent's tool-call policy.

The sandboxed execution can invoke the agent's other tools without a
per-call policy evaluation (custom tool source is pasted into the
sandbox; the others are called through the per-agent run endpoint).
When the agent's policy restricts tool calls — deny_all (load
failure), denied_tools, approval_required_tools, max_calls_per_tool,
non-allow defaults, defaults.max_tool_calls, deny/require_approval
rules, or requires_approval tool rules — run_code_with_tools refuses
before creating any sandbox. Audit-only and allow rules are not
restrictive, so a permissive policy proceeds to sandbox creation.

Mutation witness: making the refusal branch unreachable lets the
restrictive rows proceed to sandbox creation — every restrictive test
fails.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from letta.security.policy import (
    PolicyAction,
    PolicyChecker,
    PolicyCondition,
    PolicyDefaults,
    PolicyOperator,
    PolicyRule,
    ToolCallPolicy,
)
from letta.security.policy_gate import RESTRICTIVE_MESSAGE, policy_is_restrictive
from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor
from letta.settings import tool_settings

DISABLE_MESSAGE = "run_code_with_tools is disabled for this agent because its tool policy restricts tool calls."


def _audit_rule():
    return PolicyRule(
        name="secret-in-tool-args",
        condition=PolicyCondition(field="tool_args", operator=PolicyOperator.CONTAINS_SECRET, value=True),
        action=PolicyAction.AUDIT,
        priority=90,
    )


class _TRRequiresApproval:
    type = "requires_approval"
    tool_name = "web_search"


class _TRAlwaysRun:
    type = "run_always"
    tool_name = "web_search"


def _agent_state(policy=None, deny_all=False, tool_rules=None):
    """A real AgentState carrying the policy on a side attribute (the
    result model re-validates the state it is given, so the mock must
    satisfy AgentState validation)."""
    from datetime import datetime, timezone
    from uuid import uuid4

    from letta.schemas.agent import AgentState, AgentType
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory

    state = AgentState(
        id=f"agent-{uuid4()}",
        name="policy-gate-agent",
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
    state.tool_rules = tool_rules
    checker = PolicyChecker(policy if policy is not None else ToolCallPolicy())
    checker.deny_all = deny_all
    object.__setattr__(state, "policy_checker", checker)
    return state


def _executor():
    from letta.security.audit import Attribution

    return LettaBuiltinToolExecutor(
        message_manager=MagicMock(),
        agent_manager=MagicMock(),
        block_manager=MagicMock(),
        run_manager=MagicMock(),
        passage_manager=MagicMock(),
        actor=MagicMock(),
        attribution=Attribution.NO_API_PRINCIPAL,
    )


def _patch_sandbox(monkeypatch, created):
    """Install a fake AsyncSandbox (the real package is not installed in
    the test environment — the executor imports it lazily)."""

    class _FakeSandbox:
        @staticmethod
        async def create(*args, **kwargs):
            created["count"] += 1
            sandbox = MagicMock()
            sandbox.run_code = AsyncMock(side_effect=RuntimeError("test ends before run_code"))
            return sandbox

    import types

    fake_module = types.ModuleType("e2b_code_interpreter")
    fake_module.AsyncSandbox = _FakeSandbox
    monkeypatch.setitem(__import__("sys").modules, "e2b_code_interpreter", fake_module)
    return created


def _patch_loader(monkeypatch, policy=None, deny_all=False, raise_error=False):
    """Point the loader the executor uses at a canned result."""

    async def _load(state, actor=None):
        if raise_error:
            raise RuntimeError("policy load failed")
        checker = PolicyChecker(policy if policy is not None else ToolCallPolicy())
        checker.deny_all = deny_all
        return checker

    import letta.services.tool_executor.builtin_tool_executor as _bte

    monkeypatch.setattr(_bte, "_load_policy_for_state", _load)


async def _run(agent_state, monkeypatch):
    _patch_loader(monkeypatch, policy=agent_state.policy_checker.policy, deny_all=agent_state.policy_checker.deny_all)
    created = {"count": 0}
    _patch_sandbox(monkeypatch, created)
    executor = _executor()
    with patch.object(tool_settings, "e2b_api_key", "test-key-not-real", create=True):
        result = await executor.run_code_with_tools(agent_state=agent_state, code="print('x')")
    return result, created


@pytest.mark.parametrize(
    "condition",
    [
        "deny_all_load_failure",
        "denied_tools",
        "approval_required_tools",
        "max_calls_per_tool",
        "defaults_action_deny",
        "defaults_action_require_approval",
        "defaults_max_tool_calls",
        "rule_deny",
        "rule_require_approval",
        "tool_rule_requires_approval",
    ],
)
def test_restrictive_policy_refuses_before_sandbox(condition, monkeypatch):
    """Each restrictive condition: an error result carrying the message,
    and no sandbox is ever created."""
    if condition == "deny_all_load_failure":
        state = _agent_state(deny_all=True)
    elif condition == "denied_tools":
        state = _agent_state(policy=ToolCallPolicy(denied_tools=["web_search"]))
    elif condition == "approval_required_tools":
        state = _agent_state(policy=ToolCallPolicy(approval_required_tools=["web_search"]))
    elif condition == "max_calls_per_tool":
        state = _agent_state(policy=ToolCallPolicy(max_calls_per_tool={"web_search": 3}))
    elif condition == "defaults_action_deny":
        state = _agent_state(policy=ToolCallPolicy(defaults=PolicyDefaults(action=PolicyAction.DENY)))
    elif condition == "defaults_action_require_approval":
        state = _agent_state(policy=ToolCallPolicy(defaults=PolicyDefaults(action=PolicyAction.REQUIRE_APPROVAL)))
    elif condition == "defaults_max_tool_calls":
        state = _agent_state(policy=ToolCallPolicy(defaults=PolicyDefaults(max_tool_calls=5)))
    elif condition == "rule_deny":
        state = _agent_state(
            policy=ToolCallPolicy(
                rules=[
                    PolicyRule(
                        name="block-web",
                        condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="web_search"),
                        action=PolicyAction.DENY,
                    )
                ]
            )
        )
    elif condition == "rule_require_approval":
        state = _agent_state(
            policy=ToolCallPolicy(
                rules=[
                    PolicyRule(
                        name="approve-web",
                        condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="web_search"),
                        action=PolicyAction.REQUIRE_APPROVAL,
                    )
                ]
            )
        )
    elif condition == "tool_rule_requires_approval":
        state = _agent_state(tool_rules=[_TRRequiresApproval()])

    result, created = asyncio.run(_run(state, monkeypatch))
    assert result.status == "error", f"{condition}: expected an error result, got: {result}"
    assert DISABLE_MESSAGE in str(result.func_return or ""), f"{condition}: message missing: {result.func_return}"
    assert created["count"] == 0, f"{condition}: a sandbox was created ({created['count']})"


@pytest.mark.parametrize("permissive", ["no_policy", "audit_only_rules"])
def test_permissive_policy_proceeds_to_sandbox(permissive, monkeypatch):
    """A permissive policy (default empty, or audit-only rules) proceeds
    into the sandbox path — create is called."""
    if permissive == "no_policy":
        state = _agent_state()
    else:
        state = _agent_state(policy=ToolCallPolicy(rules=[_audit_rule()]))

    async def _run_permissive():
        _patch_loader(monkeypatch, policy=state.policy_checker.policy, deny_all=False)
        created = {"count": 0}
        _patch_sandbox(monkeypatch, created)
        executor = _executor()
        with patch.object(tool_settings, "e2b_api_key", "test-key-not-real", create=True):
            try:
                await executor.run_code_with_tools(agent_state=state, code="print('x')")
            except RuntimeError:
                pass
        return created

    created = asyncio.run(_run_permissive())
    assert created["count"] == 1, f"{permissive}: sandbox create called {created['count']} times, expected 1"


# --- policy_is_restrictive unit rows --------------------------------------


class _FakeChecker:
    def __init__(self, policy=None, deny_all=False):
        from letta.security.policy import ToolCallPolicy as _TCP

        self.policy = policy if policy is not None else _TCP()
        self.deny_all = deny_all


def test_unit_none_is_restrictive():
    assert policy_is_restrictive(None) is True


def test_unit_deny_all_flag():
    assert policy_is_restrictive(_FakeChecker(deny_all=True)) is True


def test_unit_denied_tools():
    assert policy_is_restrictive(_FakeChecker(ToolCallPolicy(denied_tools=["web_search"]))) is True


def test_unit_approval_required_tools():
    assert policy_is_restrictive(_FakeChecker(ToolCallPolicy(approval_required_tools=["run_code"]))) is True


def test_unit_max_calls_per_tool():
    assert policy_is_restrictive(_FakeChecker(ToolCallPolicy(max_calls_per_tool={"web_search": 3}))) is True


def test_unit_defaults_action_not_allow():
    for action in (PolicyAction.DENY, PolicyAction.REQUIRE_APPROVAL):
        assert policy_is_restrictive(_FakeChecker(ToolCallPolicy(defaults=PolicyDefaults(action=action)))) is True, action


def test_unit_defaults_max_tool_calls():
    assert policy_is_restrictive(_FakeChecker(ToolCallPolicy(defaults=PolicyDefaults(max_tool_calls=5)))) is True


def test_unit_deny_rule():
    policy = ToolCallPolicy(
        rules=[
            PolicyRule(
                name="deny",
                condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="x"),
                action=PolicyAction.DENY,
            )
        ]
    )
    assert policy_is_restrictive(_FakeChecker(policy)) is True


def test_unit_require_approval_rule():
    policy = ToolCallPolicy(
        rules=[
            PolicyRule(
                name="approve",
                condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="x"),
                action=PolicyAction.REQUIRE_APPROVAL,
            )
        ]
    )
    assert policy_is_restrictive(_FakeChecker(policy)) is True


def test_unit_tool_rule_requires_approval():
    assert policy_is_restrictive(_FakeChecker(), tool_rules=[_TRRequiresApproval()]) is True
    assert policy_is_restrictive(_FakeChecker(), tool_rules=[_TRAlwaysRun()]) is False


def test_unit_audit_only_and_empty_are_not_restrictive():
    assert policy_is_restrictive(_FakeChecker(ToolCallPolicy())) is False
    assert policy_is_restrictive(_FakeChecker(ToolCallPolicy(rules=[_audit_rule()]))) is False


def test_unit_message_text():
    assert RESTRICTIVE_MESSAGE == DISABLE_MESSAGE
