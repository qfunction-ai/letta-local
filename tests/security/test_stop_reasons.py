"""The wall-clock stop reason, the context-ratio floor at the
compaction trigger, and the batch run-limit kind.

The stop-reason tests guard behaviour: the enum member and the
classifier must exist, the default context-ratio limit is floored at
the compaction trigger (an explicit per-agent ratio keeps its exact
clamped value), and the batch job records which limit kind tripped.
"""

import pathlib
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import letta.security.agent_security as _sec
from letta.schemas.enums import RunStatus
from letta.schemas.letta_stop_reason import StopReasonType
from letta.agents.token_budget import TokenBudget
from letta.schemas.usage import LettaUsageStatistics


class TestWallClockStopReason:
    def test_the_classifier_maps_a_wall_clock_trip_to_the_new_value(self):
        assert _sec.stop_reason_for_trip("wall_clock:run_wall_clock_seconds=900 elapsed=901.0s") is (
            StopReasonType.max_wall_clock_exceeded
        )

    def test_the_classifier_maps_budget_trips_to_max_tokens_exceeded(self):
        assert _sec.stop_reason_for_trip("budget:run:total=200 limit=100") is StopReasonType.max_tokens_exceeded
        assert (
            _sec.stop_reason_for_trip("budget:context_window:context_tokens=75000 exceeds 70% of context_window")
            is StopReasonType.max_tokens_exceeded
        )

    def test_the_new_value_maps_to_failed(self):
        assert StopReasonType.max_wall_clock_exceeded.run_status is RunStatus.failed

    def test_the_new_value_is_a_real_enum_member_with_the_exact_wire_value(self):
        # openapi_letta.json is gitignored (removed from the repo in
        # 1f0d0b10c as an accidental file) — the served OpenAPI schema is
        # generated at runtime from StopReasonType, so this enum is the
        # API surface and needs no artifact edit.
        assert StopReasonType.max_wall_clock_exceeded.value == "max_wall_clock_exceeded"
        assert isinstance(StopReasonType.max_wall_clock_exceeded, StopReasonType)


class TestRatioFloorAtCompactionTrigger:
    """The default (no explicit per-agent ratio) context-ratio limit is
    floored at the compaction trigger: compaction owns the range between
    them. An explicit ratio keeps its exact (clamped) value."""

    def _agent(self, metadata, context_window=100_000):
        state = _sec.create_token_budget.__globals__  # noqa: F841 - clarity only
        class _State:
            pass

        st = _State()
        st.metadata = metadata or {}
        from letta.schemas.llm_config import LLMConfig

        st.llm_config = LLMConfig(
            model="test-model",
            model_endpoint_type="openai",
            model_endpoint="https://api.openai.com/v1",
            context_window=context_window,
        )
        return st

    def test_the_default_ratio_is_floored_at_the_compaction_trigger(self):
        state = self._agent({})  # no explicit ratio
        trigger = 90_000  # 90% of 100k
        budget = _sec.create_token_budget(state, compaction_trigger=trigger)
        # between the old 70% cap and the trigger: NOT exceeded
        decision = budget.check(step_tokens=0, total_run_tokens=75_000, current_context_tokens=75_000)
        assert decision.exceeded is False
        # above the trigger: exceeded
        decision = budget.check(step_tokens=0, total_run_tokens=91_000, current_context_tokens=91_000)
        assert decision.exceeded is True and decision.budget_type == "context_window"

    def test_an_explicit_ratio_keeps_its_exact_clamped_value(self):
        state = self._agent({"token_budget_context_ratio": 0.5})
        budget = _sec.create_token_budget(state, compaction_trigger=90_000)
        # 60% is above the explicit 50% but below the trigger: still stops
        decision = budget.check(step_tokens=0, total_run_tokens=60_000, current_context_tokens=60_000)
        assert decision.exceeded is True and decision.budget_type == "context_window"
        # 40% is below: not exceeded
        decision = budget.check(step_tokens=0, total_run_tokens=40_000, current_context_tokens=40_000)
        assert decision.exceeded is False

    def test_the_helper_reports_the_effective_limit(self):
        state = self._agent({})
        budget = _sec.create_token_budget(state, compaction_trigger=90_000)
        assert budget.context_window_effective_limit() == 90_000
        state = self._agent({"token_budget_context_ratio": 0.5})
        budget = _sec.create_token_budget(state, compaction_trigger=90_000)
        assert budget.context_window_effective_limit() == 50_000

    def test_without_a_trigger_the_old_cap_applies(self):
        state = self._agent({})
        budget = _sec.create_token_budget(state)  # v1/v2 call shape
        decision = budget.check(step_tokens=0, total_run_tokens=75_000, current_context_tokens=75_000)
        assert decision.exceeded is True and decision.budget_type == "context_window"


class TestBatchRunLimitKind:
    def test_the_batch_records_the_kind_alongside_the_reason(self):
        import letta.agents.letta_agent_batch as _batch

        trip = _batch.batch_wall_clock_decision({"run_compute_seconds": 950.0}, 900)
        assert trip is not None and trip.startswith("wall_clock:")
        # the commit wires this key next to run_limit_tripped on trip
        source = open(_batch.__file__).read()
        assert 'run_limit_kind' in source and '"wall_clock"' in source


# --------------------------------------------------------------------------------------
# Source guard: every check_run_limits trip site builds its stop reason via the
# classifier, and there are exactly seven such sites.
# --------------------------------------------------------------------------------------

_LOOP_FILES = ("letta/agents/letta_agent.py", "letta/agents/letta_agent_v2.py", "letta/agents/letta_agent_v3.py")
_EXPECTED_TRIP_SITES = 7  # v1 x3, v2 x2, v3 x2


def _scan_trip_sites(root):
    """Return (sites, offenders): each `if _trip is not None:` block after a
    check_run_limits call, and whether its LettaStopReason construction uses
    the classifier."""
    sites, offenders = [], []
    for rel in _LOOP_FILES:
        path = pathlib.Path(root) / rel
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            if "_trip is not None" not in line:
                continue
            sites.append(f"{rel}:{i + 1}")
            window = "\n".join(lines[i : i + 8])
            if "LettaStopReason" not in window:
                offenders.append(f"{rel}:{i + 1} (no stop reason built)")
            elif "stop_reason_for_trip(" not in window:
                offenders.append(f"{rel}:{i + 1} (stop reason hard-coded, not the classifier)")
    return sites, offenders


class TestSourceGuardAllTripSitesUseTheClassifier:
    def test_all_seven_trip_sites_use_the_classifier(self):
        here = str(pathlib.Path(__file__).resolve().parents[2])
        sites, offenders = _scan_trip_sites(here)
        assert len(sites) == _EXPECTED_TRIP_SITES, (
            f"expected exactly {_EXPECTED_TRIP_SITES} trip sites, found {len(sites)}: {sites}"
        )
        assert not offenders, f"trip sites not using the classifier: {offenders}"

def _usage(prompt_tokens):
    return LettaUsageStatistics(
        prompt_tokens=prompt_tokens, completion_tokens=100, total_tokens=prompt_tokens + 100, step_count=1
    )


def _fake_loop_body(compaction_defers=None, token_budget=None):
    """A minimal stand-in with exactly the attributes
    _update_global_usage_stats touches."""

    class _Body:
        def __init__(self):
            self.last_step_usage = None
            self.context_token_estimate = None
            self.usage = LettaUsageStatistics()
            self.token_budget = token_budget
            self.stop_reason = None
            self.should_continue = True
            self._budget_exceeded = False
            self._pending_ratio_trip = None
            self.logger = MagicMock()
            if compaction_defers is not None:
                self.compaction_defers_ratio_stop = compaction_defers

    return _Body()


async def _drive_update_stats(body, prompt_tokens):
    from letta.agents.letta_agent_v2 import LettaAgentV2

    await LettaAgentV2._update_global_usage_stats(body, _usage(prompt_tokens))


class TestDeferralBehaviour:
    async def test_v3_defers_the_stop_above_the_trigger(self):
        """Above the trigger (90%) the budget WOULD stop — but a v3 loop
        defers the stop to its own post-step compaction (no stop reason,
        no should_continue flip, no _budget_exceeded)."""
        from letta.agents.letta_agent_v3 import LettaAgentV3

        assert LettaAgentV3.compaction_defers_ratio_stop is True
        body = _fake_loop_body(
            compaction_defers=True,
            token_budget=TokenBudget(context_window_limit=100_000, context_window_ratio=0.7, compaction_trigger=90_000),
        )
        await _drive_update_stats(body, 95_000)  # above the trigger
        assert body._pending_ratio_trip, "expected the pending trip to be recorded"
        assert "context_window" in body._pending_ratio_trip and "effective_limit=90000" in body._pending_ratio_trip
        assert body.stop_reason is None
        assert body.should_continue is True
        assert not body._budget_exceeded

    async def test_between_the_cap_and_the_trigger_nothing_trips(self):
        """70-90%: compaction owns the range — no trip, no pending stop."""
        body = _fake_loop_body(
            compaction_defers=True,
            token_budget=TokenBudget(context_window_limit=100_000, context_window_ratio=0.7, compaction_trigger=90_000),
        )
        await _drive_update_stats(body, 75_000)
        assert body._pending_ratio_trip is None
        assert body.stop_reason is None
        assert body.should_continue is True

    async def test_v2_stops_immediately_on_the_same_context(self):
        from letta.agents.letta_agent_v2 import LettaAgentV2

        assert getattr(LettaAgentV2, "compaction_defers_ratio_stop", False) is False
        body = _fake_loop_body(
            token_budget=TokenBudget(context_window_limit=100_000, context_window_ratio=0.7),
        )
        await _drive_update_stats(body, 95_000)
        assert body.stop_reason is not None and body.stop_reason.stop_reason == "max_tokens_exceeded"
        assert body.should_continue is False
        assert body._budget_exceeded is True
        assert getattr(body, "_pending_ratio_trip", None) is None


def _make_v3_agent_for_post_step():
    """Build a real LettaAgentV3 the same way the approval behavioral tests
    do, with the run hardening overridden to the default-floor budget."""
    from letta.agents.letta_agent_v3 import LettaAgentV3
    from letta.schemas.agent import AgentState
    from letta.schemas.block import Block
    from letta.schemas.embedding_config import EmbeddingConfig
    from letta.schemas.enums import AgentType
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.memory import Memory
    from letta.schemas.user import User
    from letta.security.agent_security import RunLimits, create_token_budget
    from letta.security.audit import Attribution

    actor = User(id=f"user-{uuid.uuid4().hex[:8]}", organization_id=f"org-{uuid.uuid4().hex[:8]}", name="test-user")
    agent_state = AgentState(
        id=f"agent-{uuid.uuid4()}",
        name="stop-reason-test-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig(model="gpt-4o-mini", model_endpoint_type="openai", model_endpoint="https://x", context_window=100_000),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=Memory(agent_type=AgentType.letta_v1_agent, blocks=[Block(label="system/persona", value="p", limit=500)]),
        system="sys",
        tools=[],
        sources=[],
        blocks=[],
        message_ids=[f"message-{uuid.uuid4()}"],
    )
    with patch("letta.agents.letta_agent_v3.LLMClient.create", return_value=MagicMock()):
        agent = LettaAgentV3(agent_state=agent_state, actor=actor, attribution=Attribution.NO_API_PRINCIPAL)
    budget = create_token_budget(agent_state, compaction_trigger=90_000)
    agent.run_limits = RunLimits.for_run(budget=budget)
    agent.token_budget = budget
    return agent


def _stub_post_step_infra(agent):
    """Stub the DB-touching pieces the post-step compaction block touches;
    the compaction itself is mocked by the caller."""
    agent.logger = MagicMock()
    agent._refresh_messages = AsyncMock(side_effect=lambda msgs, **kw: msgs)
    agent.client_skills = []
    agent._get_valid_tools = AsyncMock(return_value=[{"name": "web_search"}])
    agent.response_messages = []
    agent.load_tool_call_policy = AsyncMock(return_value=None)
    agent.load_content_validation = AsyncMock(return_value=None)
    agent.load_canary = AsyncMock(return_value=None)
    agent.load_tool_call_policy = AsyncMock(return_value=None)
    agent._load_last_function_response = lambda messages: None
    agent.agent_manager.rebuild_system_prompt_async = AsyncMock(return_value=None)
    agent.agent_manager.update_message_ids_async = AsyncMock(return_value=None)
    agent.message_manager.create_many_messages_async = AsyncMock(side_effect=lambda msgs, **kw: msgs)
    from letta.schemas.step_metrics import StepMetrics

    agent._step_checkpoint_start = AsyncMock(
        return_value=(
            MagicMock(),
            MagicMock(),
            StepMetrics(id=f"step-{uuid.uuid4()}", agent_id=agent.agent_state.id),
            MagicMock(),
        )
    )
    def _finish_checkpoint(step_metrics, agent_step_span, ts):
        from letta.schemas.step import StepProgression

        return StepProgression.FINISHED, step_metrics

    agent._step_checkpoint_llm_request_finish = _finish_checkpoint
    agent.step_manager.get_step_metrics_async = AsyncMock(
        return_value=StepMetrics(id=f"step-{uuid.uuid4()}", agent_id=agent.agent_state.id)
    )
    agent.step_manager.update_step_success_async = AsyncMock(return_value=None)
    agent._step_checkpoint_finish = AsyncMock(return_value=(MagicMock(), StepMetrics(id=f"step-{uuid.uuid4()}", agent_id=agent.agent_state.id)))
    agent._checkpoint_messages = AsyncMock(return_value=None)


def _adapter_with_usage(prompt_tokens):
    from letta.schemas.usage import LettaUsageStatistics

    adapter = MagicMock()
    adapter.supports_token_streaming.return_value = False
    adapter.content = []
    adapter.reasoning_content = None
    adapter.finish_reason = "stop"
    adapter.tool_call = None
    adapter.message_id = f"message-{uuid.uuid4()}"
    adapter.usage = LettaUsageStatistics(prompt_tokens=prompt_tokens, completion_tokens=100, total_tokens=prompt_tokens + 100, step_count=1)

    async def _empty(*args, **kwargs):
        return
        yield  # pragma: no cover

    adapter.invoke_llm.side_effect = _empty
    return adapter


async def _drive_v3_post_step(agent, prompt_tokens):
    chunks = []
    message = MagicMock()
    agen = agent._step(messages=[message], llm_adapter=_adapter_with_usage(prompt_tokens), run_id=f"run-{uuid.uuid4()}")
    async for chunk in agen:
        chunks.append(chunk)
    return chunks


class TestPostStepCompactionBranch:
    """The post-step branch: after a compaction attempt, the
    deferred context-ratio stop fires only if the context is still above
    the effective limit; otherwise the pending trip is cleared and the
    run continues. Compaction itself is mocked (the branch runs after
    ``compact()`` has refreshed the estimate)."""

    def _agent(self, estimate):

        agent = _make_v3_agent_for_post_step()
        agent.token_budget = _sec.create_token_budget(
            agent.agent_state, compaction_trigger=90_000
        )
        agent.run_limits = _sec.RunLimits.for_run(budget=agent.token_budget)
        agent.context_token_estimate = estimate
        agent._pending_ratio_trip = "context_tokens=95000 exceeds 70% of context_window=100000 (effective_limit=90000)"
        audits = []

        async def _fake_audit(a, detail):
            audits.append(detail)

        agent._audit_hook = _fake_audit
        return agent, audits

    async def test_still_above_the_limit_after_compaction_stops_with_the_detail(self):

        agent, audits = self._agent(estimate=92_000)  # still above the 90k floor
        import letta.security.agent_security as _audit_target

        with patch.object(_audit_target, "audit_run_limit_trip", side_effect=agent._audit_hook):
            await agent._maybe_stop_after_compaction()
        assert agent._pending_ratio_trip is None
        assert agent.stop_reason is not None and agent.stop_reason.stop_reason == "max_tokens_exceeded"
        assert agent.should_continue is False
        assert len(audits) == 1 and "compaction attempted" in audits[0]
        assert "context still above the limit" in audits[0]

    async def test_under_the_limit_after_compaction_clears_the_trip_and_continues(self):

        agent, audits = self._agent(estimate=30_000)  # well under the floor
        import letta.security.agent_security as _audit_target

        with patch.object(_audit_target, "audit_run_limit_trip", side_effect=agent._audit_hook):
            await agent._maybe_stop_after_compaction()
        assert agent._pending_ratio_trip is None
        assert agent.stop_reason is None
        assert agent.should_continue is True
        assert audits == []

    async def test_without_a_pending_trip_it_is_a_no_op(self):
        agent, audits = self._agent(estimate=95_000)
        agent._pending_ratio_trip = None

        import letta.security.agent_security as _audit_target

        with patch.object(_audit_target, "audit_run_limit_trip", side_effect=agent._audit_hook):
            await agent._maybe_stop_after_compaction()
        assert agent.stop_reason is None
        assert audits == []

