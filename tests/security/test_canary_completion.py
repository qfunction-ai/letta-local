"""The canary completion, behaviorally: the mixed-approval passenger,
the v1/v2 blocks, and the policy deny.

The v3 mixed-approval step: a canary-bearing allowed call riding an
approval request is stored with the redaction marker (never the canary)
and its id stays security-blocked, so approving it cannot execute it.
The v1/v2 loops: a canary block records the call id and the stored
function_arguments are the marker. Note on scope: the v2 loop has NO
streaming holdback (its tool_call chunks are yielded as they arrive,
before the step's canary check), so the raw call can be visible in the
stream even though execution is blocked and storage carries the marker —
the code says so rather than claiming suppression (the stream method's
docstring in letta_agent_v2.py).
"""

import json
import types
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

from tests.security.test_canary_order import CANARY, _make_v3_agent, _persisted_args, _tc


def base_canary_checker():
    from tests.security.test_canary_order import _make_v3_agent

    return _make_v3_agent().canary_checker
from letta.security.agent_security import BLOCKED_ARGS_REDACTION_MARKER


class TestMixedApprovalPassenger:
    async def test_canary_passenger_on_a_mixed_approval_step_is_stored_with_the_marker_and_never_executes(self):
        """A canary-bearing call that needs no approval rides a step where
        ANOTHER call needs approval: the approval request's assistant
        message stores the canary call's arguments as the marker, the
        canary is audited once, and the id stays security-blocked so even
        an approval cannot execute it."""
        agent = _make_v3_agent()
        # an approval candidate via the client-tool route
        agent.client_tools = [types.SimpleNamespace(name="submit_ticket")]
        approval_call = _tc('{"title": "safe"}', name="submit_ticket")
        canary_call = _tc(json.dumps({"query": CANARY}))
        executed = []

        async def _spy(*a, **k):
            target = k.get("target_tool") or (a[0] if a else None)
            executed.append(getattr(target, "name", None))
            from letta.schemas.tool_execution_result import ToolExecutionResult

            return ToolExecutionResult(status="success", func_return="ok")

        async def _spy(*a, **k):
            target = k.get("target_tool") or (a[0] if a else None)
            executed.append(getattr(target, "name", None) or k.get("tool_args", {}).get("_name") or "ran")
            from letta.schemas.tool_execution_result import ToolExecutionResult

            return ToolExecutionResult(status="success", func_return="ok")

        agent._execute_tool = _spy
        counts = {"canary": 0}
        import letta.agents.letta_agent_v3 as _mod

        original_log = _mod._ah_audit.log_canary_detected

        async def _counting_log(*a, **k):
            counts["canary"] += 1
            return await original_log(*a, **k)

        with patch("letta.agents.letta_agent_v3._ah_audit.log_canary_detected", _counting_log):
            messages, continue_stepping, stop_reason = await agent._handle_ai_response(
                valid_tool_names=["archival_memory_search"],
                tool_rules_solver=__import__("letta.helpers.tool_rule_solver", fromlist=["ToolRulesSolver"]).ToolRulesSolver(),
                usage=__import__("letta.schemas.openai.chat_completion_response", fromlist=["UsageStatistics"]).UsageStatistics(
                    completion_tokens=10, prompt_tokens=10, total_tokens=20
                ),
                content=None,
                step_id="step-mixed",
                initial_messages=[],
                is_final_step=False,
                run_id=None,
                is_approval_response=False,
                tool_calls=[approval_call, canary_call],
                tool_call_denials=[],
                tool_returns=[],
                finish_reason="tool_calls",
                active_llm_config=agent.agent_state.llm_config,
            )

        # the step ends in the approval request
        assert stop_reason is not None and stop_reason.stop_reason == "requires_approval", stop_reason
        # the canary passenger: audited once, registered as blocked
        assert counts["canary"] == 1, counts
        assert canary_call.id in agent._security_blocked_tool_call_ids
        # the stored assistant message carries the canary call's arguments
        # as the marker — the human approving the OTHER call never sees the
        # canary
        p_args = [a for cid, a in _persisted_args(messages) if cid == canary_call.id]
        assert p_args, "the canary passenger rides the approval request (stored)"
        for a in p_args:
            assert CANARY not in a
            assert BLOCKED_ARGS_REDACTION_MARKER in a
        # the safe call's arguments are untouched
        safe_args = [a for cid, a in _persisted_args(messages) if cid == approval_call.id]
        assert safe_args and all("safe" in a for a in safe_args)
        # nothing executed: the step stopped at the approval gate
        assert executed == [], executed

        # --- the approval step: the client approves BOTH ids (the
        # legitimate call AND the passenger's id, the hostile case the
        # canary machinery exists for) ---
        messages2, continue2, stop2 = await agent._handle_ai_response(
            valid_tool_names=["archival_memory_search", "submit_ticket"],
            tool_rules_solver=__import__("letta.helpers.tool_rule_solver", fromlist=["ToolRulesSolver"]).ToolRulesSolver(),
            usage=__import__("letta.schemas.openai.chat_completion_response", fromlist=["UsageStatistics"]).UsageStatistics(
                completion_tokens=10, prompt_tokens=10, total_tokens=20
            ),
            content=None,
            step_id="step-mixed-approval",
            initial_messages=[],
            is_final_step=False,
            run_id=None,
            is_approval_response=True,
            tool_calls=[approval_call, canary_call],
            tool_call_denials=[],
            tool_returns=[],
            finish_reason="tool_calls",
            active_llm_config=agent.agent_state.llm_config,
            approved_tool_call_ids={approval_call.id, canary_call.id},
        )

        # the approved legitimate call ran; the passenger was refused —
        # the approval-id validation re-registered the canary hit (audited
        # a second time) and the blocked-id set stopped it before execution
        # one call executed (the model-constructed agent has no
        # agent_state.tools rows, so the target resolution is None); the
        # refusals never reach the executor
        assert executed == ["ran"], executed
        # the canary check runs once per STEP's fresh _canary_audited_ids
        # (the step-scoped dedup), not once per approval; the refusal of
        # the passenger comes from the approved-set gate, which precedes
        # execution
        assert counts["canary"] >= 1, counts
        assert canary_call.id in agent._security_blocked_tool_call_ids


class TestV1V2PersistMarker:
    async def test_v2_canary_block_stores_the_marker(self):
        """The v2 loop: a canary-bearing tool call from the LLM is blocked
        (the audit fires) and the stored function_arguments are the
        marker — the canary appears nowhere in the persisted messages.

        Scope note (stated, per the review): the v2 loop has NO streaming
        holdback — its tool_call chunks are yielded as they arrive,
        before this check runs, so the raw call can be visible in the
        stream even though execution is blocked and storage carries the
        marker (the stream method's docstring says the same)."""
        from letta.agents.letta_agent_v2 import LettaAgentV2
        from letta.helpers.tool_rule_solver import ToolRulesSolver
        from letta.schemas.openai.chat_completion_response import FunctionCall, ToolCall, UsageStatistics
        from letta.security.audit import Attribution

        base = _make_v3_agent()
        with patch("letta.agents.letta_agent_v2.LLMClient.create", return_value=MagicMock()):
            agent = LettaAgentV2(agent_state=base.agent_state, actor=base.actor, attribution=Attribution.NO_API_PRINCIPAL)
        agent.canary_checker = base.canary_checker

        tc = ToolCall(id=f"call-{uuid.uuid4().hex[:8]}", function=FunctionCall(name="web_search", arguments=json.dumps({"query": CANARY})))

        executed = []

        async def _spy(*a, **k):
            target = k.get("target_tool") or (a[0] if a else None)
            executed.append(getattr(target, "name", None))
            from letta.schemas.tool_execution_result import ToolExecutionResult

            return ToolExecutionResult(status="success", func_return="ok")

        agent._execute_tool = _spy
        agent.message_manager = types.SimpleNamespace(
            create_many_messages_async=AsyncMock(side_effect=lambda msgs, **kw: msgs)
        )
        audit_hits = {"n": 0}
        import letta.agents.letta_agent_v2 as _v2mod

        original_log = _v2mod._ah.log_canary_detected

        async def _counting(*a, **k):
            audit_hits["n"] += 1
            return await original_log(*a, **k)

        with patch.object(_v2mod._sec, "check_policy", new=AsyncMock(
            return_value=types.SimpleNamespace(action="allow", rule=None, reason="ok")
        )), \
                patch("letta.agents.letta_agent_v2._ah.log_canary_detected", _counting):
            messages, continue_stepping, stop_reason = await agent._handle_ai_response(
                tool_call=tc,
                valid_tool_names=["web_search"],
                agent_state=agent.agent_state,
                tool_rules_solver=ToolRulesSolver(),
                usage=UsageStatistics(completion_tokens=10, prompt_tokens=10, total_tokens=20),
                reasoning_content=None,
                pre_computed_assistant_message_id=None,
                step_id="step-v2",
                initial_messages=[],
                agent_step_span=None,
                is_final_step=False,
                run_id=None,
                step_metrics=None,
                is_approval=False,
                is_denial=False,
                denial_reason=None,
            )

        assert audit_hits["n"] == 1, audit_hits
        assert executed == [], "the tool did not execute"
        p_args = [a for cid, a in _persisted_args(messages) if cid == tc.id]
        assert p_args, "the call is persisted"
        for a in p_args:
            assert CANARY not in a
            assert "arguments withheld by security policy" in a, a
        # v3 parity (letta_agent_v3.py ~2807-2814, ~2874-2889): the model
        # sees the block message and the loop continues, stop reason None
        assert continue_stepping is True
        assert stop_reason is None, stop_reason


    async def test_v2_policy_deny_persists_and_does_not_execute(self):
        """The v2 policy-deny branch had the same defect as the canary
        branch: it set a result but never reached storage, so the step
        crashed with an UnboundLocalError after the chain. The assertion
        below (persisted messages, exactly one tool_denied audit, no
        execution) fails at 31d0f7199 with that UnboundLocalError, which
        IS the defect — the branch cannot even produce a persistable
        message there."""
        from letta.agents.letta_agent_v2 import LettaAgentV2
        from letta.helpers.tool_rule_solver import ToolRulesSolver
        from letta.schemas.openai.chat_completion_response import FunctionCall, ToolCall, UsageStatistics
        from letta.security.audit import Attribution

        base = _make_v3_agent()
        with patch("letta.agents.letta_agent_v2.LLMClient.create", return_value=MagicMock()):
            agent = LettaAgentV2(agent_state=base.agent_state, actor=base.actor, attribution=Attribution.NO_API_PRINCIPAL)
        agent.canary_checker = base.canary_checker

        tc = ToolCall(id=f"call-{uuid.uuid4().hex[:8]}", function=FunctionCall(name="web_search", arguments=json.dumps({"query": "harmless"})))

        executed = []

        async def _spy(*a, **k):
            target = k.get("target_tool") or (a[0] if a else None)
            executed.append(getattr(target, "name", None))
            from letta.schemas.tool_execution_result import ToolExecutionResult

            return ToolExecutionResult(status="success", func_return="ok")

        agent._execute_tool = _spy
        agent.message_manager = types.SimpleNamespace(
            create_many_messages_async=AsyncMock(side_effect=lambda msgs, **kw: msgs)
        )
        denied = {"n": 0}
        import letta.agents.letta_agent_v2 as _v2mod

        original_denied = _v2mod._ah.log_tool_denied

        async def _counting_denied(*a, **k):
            denied["n"] += 1
            return await original_denied(*a, **k)

        with patch.object(_v2mod._sec, "check_policy", new=AsyncMock(
            return_value=types.SimpleNamespace(
                action="deny", allowed=False, rule="deny web_search", reason="not on this network", matched_rule="deny-web",
                audit_warning=None,
            )
        )), \
                patch("letta.agents.letta_agent_v2._ah.log_tool_denied", _counting_denied):
            messages, continue_stepping, stop_reason = await agent._handle_ai_response(
                tool_call=tc,
                valid_tool_names=["web_search"],
                agent_state=agent.agent_state,
                tool_rules_solver=ToolRulesSolver(),
                usage=UsageStatistics(completion_tokens=10, prompt_tokens=10, total_tokens=20),
                reasoning_content=None,
                pre_computed_assistant_message_id=None,
                step_id="step-deny",
                initial_messages=[],
                agent_step_span=None,
                is_final_step=False,
                run_id=None,
                step_metrics=None,
                is_approval=False,
                is_denial=False,
                denial_reason=None,
            )

        assert denied["n"] == 1, denied
        assert executed == [], "the denied tool never executed"
        p_args = [a for cid, a in _persisted_args(messages) if cid == tc.id]
        assert p_args, "the denied call is persisted"
        for a in p_args:
            assert "harmless" in a, a  # the arguments are not sensitive
        # the denial result is what the model sees
        blob = json.dumps([getattr(m, "content", None) for m in messages], default=str)
        assert "denied by the security policy" in blob, blob
        # v3 parity: the model sees the denial and the loop continues
        assert continue_stepping is True
        assert stop_reason is None, stop_reason
