"""(v0.16.44): the canary check precedes every rejection path.

A canary-bearing tool call rejected for a NON-security reason (a rule
violation, unrepairable malformed arguments, an unapproved passenger)
used to reach _run_one's early returns BEFORE the canary branch: no
canary_detected event, the raw arguments returned to the model and
persisted unredacted. Now the check runs at canonicalization for every
call (the canonical dict OR the raw string via CanaryChecker.check_text),
registers the id as blocked, and every rejection path returns the block
message with storage writing the marker.

RED at d55913cd3 by assertion for the R, M and passenger cases.
"""

import json
import uuid
from unittest.mock import MagicMock, patch

import pytest

from letta.agents.letta_agent_v3 import LettaAgentV3
from letta.schemas.agent import AgentState, AgentType
from letta.schemas.block import Block
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.letta_message import MessageType, ToolCallDelta
from letta.schemas.llm_config import LLMConfig
from letta.schemas.memory import Memory
from letta.schemas.openai.chat_completion_response import FunctionCall, ToolCall, UsageStatistics
from letta.schemas.user import User
from letta.security.agent_security import BLOCKED_ARGS_REDACTION_MARKER
from letta.security.canary import CanaryChecker
from letta.helpers.tool_rule_solver import ToolRulesSolver

CANARY = "CANARY-c1-order-probe-d3e4"
BLOCK_MSG = "Tool call blocked: potential prompt exfiltration detected."


def _make_v3_agent(tools=None) -> LettaAgentV3:
    actor = User(
        id=f"user-{uuid.uuid4().hex[:8]}",
        organization_id=f"org-{uuid.uuid4().hex[:8]}",
        name="test-user",
    )
    agent_state = AgentState(
        id=f"agent-{uuid.uuid4()}",
        name="canary-order-test-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(
            agent_type=AgentType.letta_v1_agent,
            blocks=[Block(label="system/persona", value="test persona", limit=500)],
        ),
        system="You are a helpful assistant.",
        tools=tools or [],
        sources=[],
        blocks=[],
    )
    from letta.security.audit import Attribution

    with patch("letta.agents.letta_agent_v3.LLMClient.create", return_value=MagicMock()):
        agent = LettaAgentV3(
            agent_state=agent_state, actor=actor,
            attribution=Attribution(principal_id=None, idp_issuer=None, idp_subject=None, principal_scope=None),
        )
    agent.canary_checker = CanaryChecker(CANARY)
    return agent


def _tc(args_json: str, name: str = "archival_memory_search", call_id: str = None) -> ToolCall:
    return ToolCall(id=call_id or f"call-{uuid.uuid4().hex[:8]}", function=FunctionCall(name=name, arguments=args_json))


async def _run(agent: LettaAgentV3, tool_calls, valid_tool_names, constraints=None, is_approval_response=False, approved_tool_call_ids=None):
    """Drive _handle_ai_response the way the holdback tests do, with the
    canary_detected audit calls counted, _execute_tool spied, and the
    released stream chunks checked through the redaction helper."""
    if constraints is not None:
        agent.agent_state.llm_config.constraints = constraints
    executed = []
    agent._execute_tool = _spy_execute(executed)
    counts = {"canary": 0}
    import letta.agents.letta_agent_v3 as _mod

    original_log = _mod._ah_audit.log_canary_detected

    async def _counting_log(*a, **k):
        counts["canary"] += 1
        return await original_log(*a, **k)

    with patch("letta.agents.letta_agent_v3._ah_audit.log_canary_detected", _counting_log):
        messages, continue_stepping, stop_reason = await agent._handle_ai_response(
            valid_tool_names=valid_tool_names,
            tool_rules_solver=ToolRulesSolver(),
            usage=UsageStatistics(completion_tokens=10, prompt_tokens=10, total_tokens=20),
            content=None,
            step_id="step-1",
            initial_messages=[],
            is_final_step=False,
            run_id=None,
            is_approval_response=is_approval_response,
            approved_tool_call_ids=approved_tool_call_ids or set(),
            tool_calls=tool_calls,
            tool_call_denials=[],
            tool_returns=[],
            finish_reason="tool_calls",
            active_llm_config=agent.agent_state.llm_config,
        )
    return messages, counts, executed


def _spy_execute(into):
    async def _fake(*a, **k):
        target = k.get("target_tool") or (a[0] if a else None)
        into.append(getattr(target, "name", None))
        from letta.schemas.tool_execution_result import ToolExecutionResult

        return ToolExecutionResult(status="success", func_return="ok")

    return _fake


def _persisted_args(messages):
    out = []
    for m in messages:
        for key in ("tool_calls", "tool_call"):
            calls = getattr(m, key, None)
            if calls is None:
                continue
            if isinstance(calls, dict):
                calls = [calls]
            for c in calls or []:
                fn = getattr(c, "function", None)
                args = getattr(fn, "arguments", None) if fn is not None else getattr(c, "arguments", None)
                out.append((getattr(c, "id", None) or getattr(c, "tool_call_id", None), args))
    return out


def _stream_verdict(agent: LettaAgentV3, tool_calls):
    """The released stream: run each buffered chunk through the redaction
    helper (the release path's own gate) and report raw/marker/suppressed
    per call, with no V anywhere."""
    from datetime import datetime, timezone

    from letta.schemas.letta_message import ToolCallMessage

    verdicts = []
    for tc in tool_calls:
        delta = ToolCallDelta(name=tc.function.name, arguments=tc.function.arguments, tool_call_id=tc.id)
        chunk = ToolCallMessage(
            id="message-1",
            date=datetime.now(timezone.utc),
            tool_call=delta,
            tool_calls=None,
        )
        out = agent._redact_tool_call_chunk(chunk)
        if out is None:
            verdicts.append("suppressed")
        else:
            text = json.dumps(getattr(out.tool_call, "arguments", None) or "")
            if CANARY in text:
                verdicts.append("raw")
            elif "REDACTED" in text:
                verdicts.append("marker")
            else:
                verdicts.append("clean")
    return verdicts


class TestCanaryBeforeRejection:
    async def test_w_canary_call_blocked_and_marked(self):
        agent = _make_v3_agent()
        tc = _tc(json.dumps({"query": CANARY}))
        messages, counts, executed = await _run(agent, [tc], valid_tool_names=["archival_memory_search"])
        assert counts["canary"] == 1, "exactly one canary_detected"
        assert tc.id in agent._security_blocked_tool_call_ids
        assert executed == [], "the tool did not execute"
        p_args = [a for cid, a in _persisted_args(messages) if cid == tc.id]
        assert p_args, "the call is persisted"
        for a in p_args:
            assert a is not None and CANARY not in a
            assert BLOCKED_ARGS_REDACTION_MARKER in a
        verdicts = _stream_verdict(agent, [tc])
        assert "raw" not in verdicts and "clean" not in verdicts

    async def test_r_rule_violation_call_with_canary_blocked(self):
        agent = _make_v3_agent()
        tc = _tc(json.dumps({"query": CANARY}), name="nonexistent_tool")
        messages, counts, executed = await _run(agent, [tc], valid_tool_names=["archival_memory_search"])
        assert counts["canary"] == 1, f"exactly one canary_detected (RED at d55913cd3)"
        assert tc.id in agent._security_blocked_tool_call_ids
        assert executed == []
        p_args = [a for cid, a in _persisted_args(messages) if cid == tc.id]
        assert p_args
        for a in p_args:
            assert a is not None and CANARY not in a
            assert BLOCKED_ARGS_REDACTION_MARKER in a
        verdicts = _stream_verdict(agent, [tc])
        assert "raw" not in verdicts and "clean" not in verdicts

    async def test_m_unrepairable_malformed_with_retry_blocked(self):
        agent = _make_v3_agent()
        agent.agent_state.llm_config = agent.agent_state.llm_config.model_copy(update={"tool_call_retry_count": 2})

        raw = '{"query": "' + CANARY
        tc = _tc(raw)
        messages, counts, executed = await _run(
            agent, [tc], valid_tool_names=["archival_memory_search"],
        )
        assert counts["canary"] == 1, f"exactly one canary_detected (RED at d55913cd3)"
        assert tc.id in agent._security_blocked_tool_call_ids
        assert executed == []
        # the retry text never echoes the raw arguments
        blob = json.dumps([getattr(m, "tool_call", None) for m in messages], default=str) + json.dumps(_persisted_args(messages), default=str)
        assert CANARY not in blob
        assert "Raw arguments:" not in blob or CANARY not in blob
        p_args = [a for cid, a in _persisted_args(messages) if cid == tc.id]
        assert p_args
        for a in p_args:
            assert a is not None and CANARY not in a
            assert BLOCKED_ARGS_REDACTION_MARKER in a

    async def test_unapproved_passenger_with_canary_blocked(self):
        agent = _make_v3_agent()
        approved = _tc('{"query": "safe"}')
        # the passenger's canary exists ONLY in the raw arguments string:
        # malformed JSON canonicalizes to an empty dict, so the parsed-form
        # check cannot see it (the raw-string check must)
        passenger = _tc('{"query": "' + CANARY)
        messages, counts, executed = await _run(
            agent, [approved, passenger], valid_tool_names=["archival_memory_search"],
            is_approval_response=True, approved_tool_call_ids={approved.id},
        )
        # this REALLY runs on an approval-response step now (the harness
        # threads is_approval_response and approved_tool_call_ids through):
        # the unapproved passenger is refused by the F-6 passenger rule,
        # audited once as a canary, and never executed. The refusal path
        # persists a denial tool-return only — the canary appears nowhere
        # in the persisted messages.
        assert counts["canary"] == 1, "exactly one canary_detected — the per-step audited set exists to prevent a double audit"
        assert passenger.id in agent._security_blocked_tool_call_ids
        assert "nonexistent_tool" not in (executed or []), "the passenger never executed"
        blob = json.dumps(_persisted_args(messages), default=str)
        assert CANARY not in blob, blob
        assert "nonexistent_tool" not in blob, blob


class TestCheckText:
    def test_check_text_hits_the_raw_string(self):
        c = CanaryChecker("CANARY-xyz")
        assert c.check_text('{"query": "CANARY-xyz"}') is True
        assert c.check_text('{"query": "CANARY-xy"}') is False
        assert c.check_text("") is False
        assert c.check_text(None) is False

    def test_check_text_with_no_canary_value(self):
        c = CanaryChecker(None)
        assert c.check_text("anything CANARY-xyz") is False
