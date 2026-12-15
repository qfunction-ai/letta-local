"""The per-agent tool run endpoint applies the agent's policy.

POST /v1/agents/{agent_id}/tools/{tool_name}/run is an execution path
into the agent's tools, so the agent's tool-call policy applies here
exactly as in the agent loop: the same fail-closed loader, the same
argument canonicalization (executed args are the canonical ones), and
the same check call so the audit trail matches.

deny -> 403 and the executor is not called; require_approval -> 403
(says the tool requires approval and must run through the agent);
policy load failure -> 403 (fail-closed); allow -> runs as today with
the canonical args. A denial records a TOOL_DENIED audit event.
"""

import asyncio
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

import letta.security.agent_security as _sec_module
import letta.server.rest_api.routers.v1.agents as agents_router
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.schemas.user import User
from letta.security.audit import SecurityEventType
from letta.security.policy import (
    PolicyAction,
    PolicyChecker,
    PolicyCondition,
    PolicyOperator,
    PolicyRule,
    ToolCallPolicy,
)


class _Sham:
    """Spy on audit events through the shim's audit logger."""

    def __init__(self):
        self.events = []

    async def log(self, **kwargs):
        self.events.append(kwargs)


def _actor():
    return User(id="user-00000000-0000-0000-0000-000000000001", name="route-actor")


def _route_env(monkeypatch, policy=None, deny_all=False, load_error=False, tool_schema=None, tool_rules=None, metadata=None):
    """Stub everything the route touches up to the executor, capture the
    executor call, and fix the policy the loader returns."""
    actor = _actor()
    agent = MagicMock()
    agent.tools = [MagicMock(name="web_search", **{})]
    agent.tools[0].name = "web_search"
    agent.tools[0].json_schema = tool_schema
    agent.tool_exec_environment_variables = []
    agent.tool_rules = tool_rules
    agent.metadata = metadata if metadata is not None else {}

    called = {"count": 0, "args": None}

    async def _fake_execute(self, function_name, function_args, tool, actor=None, agent_step_span=None, **kwargs):
        called["count"] += 1
        called["args"] = function_args
        return ToolExecutionResult(status="success", func_return="ok")

    from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager

    monkeypatch.setattr(ToolExecutionManager, "execute_tool_async", _fake_execute)

    audit_spy = _Sham()

    async def _fake_load(shim):
        if load_error:
            raise RuntimeError("policy load failed")
        shim.policy_checker = PolicyChecker(policy if policy is not None else ToolCallPolicy())
        shim.policy_checker.deny_all = deny_all
        shim.audit_logger = audit_spy

    monkeypatch.setattr(_sec_module, "load_tool_call_policy", _fake_load)

    server = MagicMock()
    server.message_manager = MagicMock()
    server.agent_manager = MagicMock()
    server.block_manager = MagicMock()
    server.run_manager = MagicMock()
    server.passage_manager = MagicMock()

    async def _get_actor(actor_id):
        return actor

    async def _get_agent(agent_id, actor_, include_relationships=None):
        return agent

    server.user_manager.get_actor_or_default_async = _get_actor
    server.agent_manager.get_agent_by_id_async = _get_agent

    request = MagicMock()
    request.args = {"query": "hello"}

    return actor, server, request, called, audit_spy


def _call_route(server, actor, request):
    return asyncio.run(
        agents_router.run_tool_for_agent(
            agent_id="agent-11111111-1111-1111-1111-111111111111",
            tool_name="web_search",
            request=request,
            server=server,
            headers=MagicMock(actor_id=actor.id),
        )
    )


def test_deny_returns_403_and_executor_not_called(monkeypatch):
    policy = ToolCallPolicy(
        rules=[
            PolicyRule(
                name="block-search",
                condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="web_search"),
                action=PolicyAction.DENY,
            )
        ]
    )
    actor, server, request, called, audit_spy = _route_env(monkeypatch, policy=policy)
    with pytest.raises(HTTPException) as excinfo:
        _call_route(server, actor, request)
    assert excinfo.value.status_code == 403, f"expected 403, got {excinfo.value.status_code}"
    assert called["count"] == 0, f"the executor must not run for a denied call, ran {called['count']} times"
    denied = [e for e in audit_spy.events if e.get("event_type") == SecurityEventType.TOOL_DENIED]
    assert denied, "the denial must record a TOOL_DENIED audit event"


def test_require_approval_returns_403_and_executor_not_called(monkeypatch):
    policy = ToolCallPolicy(
        rules=[
            PolicyRule(
                name="approve-search",
                condition=PolicyCondition(field="tool_name", operator=PolicyOperator.EQ, value="web_search"),
                action=PolicyAction.REQUIRE_APPROVAL,
            )
        ]
    )
    actor, server, request, called, _ = _route_env(monkeypatch, policy=policy)
    with pytest.raises(HTTPException) as excinfo:
        _call_route(server, actor, request)
    assert excinfo.value.status_code == 403, f"expected 403, got {excinfo.value.status_code}"
    assert "approval" in str(excinfo.value.detail).lower(), f"the message must mention approval: {excinfo.value.detail}"
    assert called["count"] == 0, "the executor must not run for an approval-gated call"


def test_load_failure_returns_403_fail_closed(monkeypatch):
    actor, server, request, called, _ = _route_env(monkeypatch, load_error=True)
    with pytest.raises(HTTPException) as excinfo:
        _call_route(server, actor, request)
    assert excinfo.value.status_code == 403, f"expected 403, got {excinfo.value.status_code}"
    assert called["count"] == 0, "the executor must not run when the policy cannot be loaded"


def test_allow_runs_with_canonical_args(monkeypatch):
    actor, server, request, called, _ = _route_env(monkeypatch)
    result = _call_route(server, actor, request)
    assert result.status == "success", f"an allowed call must run: {result}"
    assert called["count"] == 1, f"the executor must run exactly once, ran {called['count']} times"
    # the executed args are the CANONICAL args: the raw value is a plain
    # string here, so canonicalization passes it through unchanged — the
    # route must hand the executor what the check saw.
    assert called["args"] == {"query": "hello"}, f"executed args must be the canonical ones: {called['args']}"


def test_allow_canonicalizes_stringified_json_args(monkeypatch):
    """A stringified-JSON arg value is decoded before check and execution
    (the route uses the same canonicalizer as the loop)."""
    schema = {
        "parameters": {
            "properties": {
                "payload": {"type": "object"},
            }
        }
    }
    actor, server, request, called, _ = _route_env(monkeypatch, tool_schema=schema)
    request.args = {"payload": '{"inner": "value"}'}
    result = _call_route(server, actor, request)
    assert result.status == "success", f"an allowed call must run: {result}"
    assert called["args"] == {"payload": {"inner": "value"}}, f"executed args must be canonical (decoded): {called['args']}"


class _TRRequiresApproval:
    type = "requires_approval"
    tool_name = "web_search"


def test_requires_approval_tool_rule_returns_403(monkeypatch):
    """A requires_approval tool rule gates the endpoint exactly like a
    policy require_approval match — the tool does not run."""
    actor, server, request, called, _ = _route_env(monkeypatch, tool_rules=[_TRRequiresApproval()])
    with pytest.raises(HTTPException) as excinfo:
        _call_route(server, actor, request)
    assert excinfo.value.status_code == 403, f"expected 403, got {excinfo.value.status_code}"
    assert "approval" in str(excinfo.value.detail).lower(), f"the message must mention approval: {excinfo.value.detail}"
    assert called["count"] == 0, "the executor must not run for an approval-gated tool rule"


class _BadValidator:
    """An argument validator that rejects everything (proves the opt-in
    flag is honored on the endpoint)."""

    @staticmethod
    def validate_tool_args(tool_name, args, schema):
        return "argument rejected by test validator"


def test_opted_in_argument_validation_refuses(monkeypatch):
    """Argument validation runs by default (metadata no longer
    decides); under arg_validation_mode=deny a rejected argument is
    refused."""
    from letta.settings import settings

    monkeypatch.setattr(settings, "arg_validation_mode", "deny")
    actor, server, request, called, _ = _route_env(
        monkeypatch, metadata={"enable_content_validation": True}
    )
    import letta.security.tool_arg_validator as _tav

    monkeypatch.setattr(_tav, "validate_tool_args", _BadValidator.validate_tool_args, raising=False)
    with pytest.raises(HTTPException) as excinfo:
        _call_route(server, actor, request)
    assert excinfo.value.status_code == 403, f"expected 403, got {excinfo.value.status_code}"
    assert called["count"] == 0, "the executor must not run when argument validation rejects the call"
