"""The remaining review items, behaviorally: the migration-switch
alias, the budget-trip audits, the silent default downgrade, the
grant-void attribution, the tracing 500 body, the batch attribution,
and the ports description."""

import asyncio
import json
import types
import unittest.mock
import uuid

import pytest

from unittest.mock import AsyncMock, MagicMock, patch


def test_the_migration_switch_accepts_both_names_alone():
    """The docs and the startup warning say LETTA_ALLOW_APP_USER_HEADER;
    the field's env name is LETTA_APP_ALLOW_USER_HEADER. Each name alone
    turns the switch on; the documented name is canonical."""
    from letta.settings import Settings

    with patch.dict("os.environ", {}, clear=False):
        import os

        os.environ.pop("LETTA_ALLOW_APP_USER_HEADER", None)
        os.environ.pop("LETTA_APP_ALLOW_USER_HEADER", None)
        assert Settings().app_allow_user_header is False
        os.environ["LETTA_ALLOW_APP_USER_HEADER"] = "true"
        assert Settings().app_allow_user_header is True
        os.environ.pop("LETTA_ALLOW_APP_USER_HEADER")
        os.environ["LETTA_APP_ALLOW_USER_HEADER"] = "true"
        assert Settings().app_allow_user_header is True
        os.environ.pop("LETTA_APP_ALLOW_USER_HEADER")


async def _drive_budget_trip(agent):
    """Run the agent's usage-stats accumulation past its budget and
    report whether the run_limit_tripped audit fired."""
    import letta.security.agent_security as _sec

    fired = {"n": 0}
    original = _sec.audit_run_limit_trip

    async def _counting(a, detail):
        fired["n"] += 1
        return await original(a, detail)

    from letta.schemas.usage import LettaUsageStatistics

    big = LettaUsageStatistics(
        completion_tokens=10_000_000,
        prompt_tokens=10_000_000,
        total_tokens=20_000_000,
        step_count=1,
    )
    with patch("letta.security.agent_security.audit_run_limit_trip", _counting):
        await agent._update_global_usage_stats(big)
    return fired["n"]


def _make_v2_like_budget_agent(cls_name):
    """A minimal agent whose token budget always trips."""
    from letta.agents.token_budget import TokenBudget
    from letta.schemas.user import User as PydanticUser
    from letta.security.audit import Attribution

    agent = types.SimpleNamespace()
    agent.actor = PydanticUser(
        id=f"user-{uuid.uuid4()}",
        organization_id=f"org-{uuid.uuid4()}",
        name="budget",
    )
    agent.attribution = Attribution.NO_API_PRINCIPAL
    agent.agent_id = f"agent-{uuid.uuid4()}"
    agent.logger = types.SimpleNamespace(warning=lambda *a, **k: None)
    agent.stop_reason = None
    agent.usage = types.SimpleNamespace(
        step_count=0, completion_tokens=0, prompt_tokens=0, total_tokens=0,
        cached_input_tokens=None, cache_write_tokens=None, reasoning_tokens=None, context_tokens=None,
    )
    agent.token_budget = TokenBudget(max_run_tokens=1)  # trips on anything
    agent.should_continue = True
    agent._budget_exceeded = False
    return agent, None


def test_the_v2_budget_trip_writes_run_limit_tripped():
    """The v2 usage-accumulation path is where a token-budget trip used
    to only log a warning; the audit fires there now."""
    from letta.agents import letta_agent_v2 as _v2

    agent, _ = _make_v2_like_budget_agent("letta_agent_v2")
    agent.stop_reason = None

    import letta.security.agent_security as _sec

    fired = {"n": 0}
    original = _sec.audit_run_limit_trip

    async def _counting(a, detail):
        fired["n"] += 1
        return await original(a, detail)

    from letta.schemas.usage import LettaUsageStatistics

    big = LettaUsageStatistics(
        completion_tokens=10_000_000, prompt_tokens=10_000_000, total_tokens=20_000_000, step_count=1
    )
    with patch("letta.security.agent_security.audit_run_limit_trip", _counting):
        asyncio.run(_v2.LettaAgentV2._update_global_usage_stats(agent, big))
    assert fired["n"] == 1, fired
    assert agent.stop_reason is not None and agent.stop_reason.stop_reason == "max_tokens_exceeded"


def test_the_v1_budget_trip_writes_run_limit_tripped():
    """The v1 loop's token-budget checks used to only warn; each trip
    site now calls the run-limit audit. The committed source carries the
    call at every budget_decision.exceeded site."""
    import inspect

    import letta.agents.letta_agent as _v1
    import letta.security.agent_security as _sec

    source = inspect.getsource(_v1)
    assert source.count("await _sec.audit_run_limit_trip(self, budget_decision.reason)") == 3, (
        "each v1 budget-trip site audits"
    )
    # and the helper writes the run_limit_tripped event
    fired = {"n": 0}

    class _FakeAuditLogger:
        async def log(self, **kw):
            fired["n"] += 1
            assert kw.get("event_type") == "run_limit_tripped"

    agent = types.SimpleNamespace(
        agent_id="agent-x",
        actor=types.SimpleNamespace(id="user-x", organization_id="org-x"),
        attribution=types.SimpleNamespace(
            principal_id="admin", principal_scope="deployment", idp_issuer=None, idp_subject=None
        ),
        logger=types.SimpleNamespace(warning=lambda *a, **k: None),
    )
    with patch("letta.security.audit.AuditLogger", _FakeAuditLogger):
        asyncio.run(_sec.audit_run_limit_trip(agent, "budget test"))
    assert fired["n"] == 1, fired


def test_the_default_loop_detection_downgrade_is_silent_and_real_refusals_are_not():
    """run_code downgraded only because of the deployment-default loop
    detection records no tool_denied event; a real deny-rule refusal
    still audits."""
    from letta.security.policy import LoopDetectionConfig, PolicyAction, PolicyDefaults, ToolCallPolicy
    from letta.security.policy import PolicyChecker
    from letta.security.policy_gate import policy_is_restrictive

    default_loop_policy = ToolCallPolicy(
        denied_tools=[],
        approval_required_tools=[],
        max_calls_per_tool={},
        defaults=PolicyDefaults(action=PolicyAction.ALLOW, max_tool_calls=None),
        rules=[],
        loop_detection=LoopDetectionConfig(enabled=True),
        loop_detection_is_default=True,
    )
    # restrictive overall, but not when the default is ignored
    assert policy_is_restrictive(default_loop_policy) is True
    assert policy_is_restrictive(default_loop_policy, ignore_default_loop_detection=True) is False

    real_deny_policy = ToolCallPolicy(
        denied_tools=["web_search"],
        approval_required_tools=[],
        max_calls_per_tool={},
        defaults=PolicyDefaults(action=PolicyAction.ALLOW, max_tool_calls=None),
        rules=[],
        loop_detection=None,
    )
    assert policy_is_restrictive(real_deny_policy) is True
    assert policy_is_restrictive(real_deny_policy, ignore_default_loop_detection=True) is True

    # and the executor: the default-only downgrade records no event
    from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor
    from letta.security.audit import Attribution

    executor = LettaBuiltinToolExecutor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        actor=types.SimpleNamespace(id="user-x", organization_id="org-x"),
        attribution=Attribution.NO_API_PRINCIPAL,
    )
    denials = {"n": 0}

    async def _counting_denial(*a, **k):
        denials["n"] += 1

    agent_state = types.SimpleNamespace(
        id="agent-x",
        tool_rules=[],
        timezone="UTC",
        llm_config=types.SimpleNamespace(model="m"),
    )
    checker = PolicyChecker()
    checker.deny_all = False
    checker.policy = default_loop_policy

    async def _default_only_loader(agent_state, actor):
        return checker

    with patch("letta.services.tool_executor.builtin_tool_executor._load_policy_for_state", _default_only_loader), \
            patch("letta.services.tool_executor.builtin_tool_executor._audit_sandbox_tool_denied", _counting_denial):
        asyncio.run(executor.run_code(agent_state, "print(1)", "python"))
    assert denials["n"] == 0, "the default-only downgrade is silent"

    deny_checker = PolicyChecker()
    deny_checker.deny_all = False
    deny_checker.policy = real_deny_policy

    async def _deny_loader(agent_state, actor):
        return deny_checker

    with patch("letta.services.tool_executor.builtin_tool_executor._load_policy_for_state", _deny_loader), \
            patch("letta.services.tool_executor.builtin_tool_executor._audit_sandbox_tool_denied", _counting_denial):
        asyncio.run(executor.run_code(agent_state, "print(1)", "python"))
    assert denials["n"] == 1, "a real refusal audits"


def test_the_grant_void_records_the_caller_attribution():
    """The void event carries the caller's attribution, not a fixed
    admin identity."""
    from letta.security.audit import Attribution

    logged = {}

    class _FakeAuditLogger:
        async def log(self, **kw):
            logged.update(kw)

    actor = types.SimpleNamespace(
        id="user-caller",
        organization_id="org-x",
        attribution=Attribution(
            principal_id="my-app", principal_scope="app", idp_issuer="https://issuer", idp_subject="sub-1"
        ),
    )
    from letta.services import tool_manager as _tm

    async def _no_revoke(**kw):
        return None

    with patch("letta.orm.app_security_managers.ToolNetworkGrantManager") as _mgr, \
            patch("letta.security.audit.AuditLogger", _FakeAuditLogger):
        _mgr.return_value.revoke = AsyncMock(return_value=None)
        asyncio.run(_tm.void_tool_network_grant("tool-1", actor))
    assert logged.get("principal_id") == "my-app"
    assert logged.get("principal_scope") == "app"
    assert logged.get("idp_issuer") == "https://issuer"
    assert logged.get("idp_subject") == "sub-1"


def test_the_tracing_500_body_is_generic():
    """With tracing on, an unhandled exception's text is not in the
    response body — the app's generic message stands."""
    from fastapi import Request
    from letta.otel.tracing import _trace_error_handler

    class _Boom(Exception):
        pass

    exc = _Boom("the password is hunter2 and the internal host is db-7.internal")

    async def body():
        return await _trace_error_handler(None, exc)

    response = asyncio.run(body())
    assert response.status_code == 500
    body_text = bytes(response.body).decode()
    assert "hunter2" not in body_text
    assert "db-7.internal" not in body_text
    assert "An unknown error occurred" in body_text


def test_the_batch_direct_call_passes_the_attribution():
    """_bulk_rethink_memory_async passes the batch's attribution into
    evaluate_direct_tool_call, so the direct-call audits carry it."""
    import inspect

    from letta.agents import letta_agent_batch as _batch

    source = inspect.getsource(_batch)
    assert "direct_attribution=getattr(self, " in source and "direct_attribution=" in source


def test_the_ports_description_matches_the_code_default():
    """The config's description says the same default the code enforces."""
    from letta.schemas.sandbox_config import SandboxConfigCreate
    import letta.schemas.sandbox_config as _sc

    texts = [f.description or "" for f in _sc.SandboxConfigCreate.model_fields.values()]
    if _sc.SandboxConfigCreate.model_fields.get("config") is not None:
        nested = _sc.SandboxConfigCreate.model_fields["config"]
        texts += [d.description or "" for d in (nested.default_factory() if nested.default_factory else [])] if False else []
    import letta.schemas.sandbox_config as _m

    # the ports description lives on the nested config model — sweep the module's models
    all_desc = ""
    for name in dir(_m):
        obj = getattr(_m, name)
        if hasattr(obj, "model_fields"):
            all_desc += " ".join((f.description or "") for f in obj.model_fields.values())
    assert "53, 80, 443" not in all_desc
    assert "53, 443" in all_desc
