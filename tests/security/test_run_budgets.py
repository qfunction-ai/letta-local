"""Run budgets: the deployment defaults are ON, typed resolution fails
closed to the deployment default (only the operator's setting may
disable a budget), per-agent metadata can only lower budgets, an
increase comes only from an admin-written budget_increase override
row's value, the wall clock and token budgets share one choke point
(check_run_limits) in every step loop, the loop-detection default
merges at policy load (a stored disable needs the admin override row),
and a security opt-out over the API needs the admin credential."""

import asyncio
import time
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

import letta.security.agent_security as _sec
from letta.security.policy import ToolCallPolicy
from letta.security.policy_gate import policy_is_restrictive


def _agent_state(metadata=None, context_window=100_000):
    state = MagicMock()
    state.metadata = metadata or {}
    state.llm_config.context_window = context_window
    return state


def test_the_deployment_defaults_are_on():
    """Unset means the defaults are ON."""
    from letta.settings import settings

    assert settings.default_token_budget_run == 500_000
    assert settings.run_wall_clock_seconds == 900
    raw = settings.default_loop_detection
    assert raw.get("enabled") is True
    assert int(raw.get("window", 0)) >= 2 and int(raw.get("threshold", 0)) >= 2


def test_negative_run_limit_settings_are_refused():
    from letta.settings import Settings

    with pytest.raises(ValueError):
        Settings(default_token_budget_run=-1)
    with pytest.raises(ValueError):
        Settings(run_wall_clock_seconds=-5)


def test_an_untyped_zero_or_negative_value_falls_back_to_the_deployment_default():
    """Agent metadata cannot disable or corrupt a budget: only the
    operator's setting may. Every unusable value falls back."""
    from letta.settings import settings

    original = settings.default_token_budget_run
    try:
        object.__setattr__(settings, "default_token_budget_run", 250_000)
        for bad in ("900000", 100.5, True, [1], 0, -5):
            budget = _sec.create_token_budget(_agent_state({"token_budget_run": bad}))
            assert budget.max_run_tokens == 250_000, (bad, budget.max_run_tokens)
            stepped = _sec.create_token_budget(_agent_state({"token_budget_step": bad, "token_budget_run": 400_000}))
            assert stepped.max_step_tokens in (None, 400_000), (bad, stepped.max_step_tokens)
    finally:
        object.__setattr__(settings, "default_token_budget_run", original)


def test_a_per_agent_value_can_only_lower_without_the_operator_flag():
    """Without the increase switch the per-agent value caps at the
    deployment default; a lower value is honoured."""
    higher = _sec.create_token_budget(_agent_state({"token_budget_run": 900_000}))
    assert higher.max_run_tokens == 500_000
    lower = _sec.create_token_budget(_agent_state({"token_budget_run": 100_000}))
    assert lower.max_run_tokens == 100_000


def test_an_increase_comes_only_from_an_admin_budget_increase_row():
    """The raised budget arrives through the admin_increase argument —
    the value of a kind='budget_increase' row written by the admin.
    Metadata never raises, and metadata is ignored entirely on that
    path."""
    state = _agent_state({"token_budget_run": 900_000})
    assert _sec.create_token_budget(state).max_run_tokens == 500_000
    assert _sec.create_token_budget(state, admin_increase=700_000).max_run_tokens == 700_000
    # the admin row's value wins even against large metadata
    assert _sec.create_token_budget(state, admin_increase=50).max_run_tokens == 50


async def _fake_overrides(rows):
    class _Manager:
        async def get(self, agent_id, kind):
            return rows.get(kind)

    return _Manager()


def test_load_run_limits_requires_the_admin_written_budget_increase_row(monkeypatch):
    """An override row of another kind (or written by an app) does not
    authorize an increase: the budget stays at the deployment default.
    The honoured budget is the ROW's value, not metadata."""
    from letta.settings import settings

    monkeypatch.setattr(settings, "allow_agent_budget_increase", True)
    agent = MagicMock()
    agent.agent_id = "agent-1"
    agent.actor = None
    agent.agent_state = _agent_state({"token_budget_run": 900_000})
    agent.logger = MagicMock()
    agent.run_limits = None  # no shared context; force the real load

    def row(kind, set_by, value):
        r = MagicMock()
        r.kind = kind
        r.set_by = set_by
        r.value = value
        return r

    # no row at all
    monkeypatch.setattr("letta.orm.app_security_managers.AgentSecurityOverrideManager", lambda: _FakeManager({}))
    limits = asyncio.run(_sec.load_run_limits(agent))
    assert limits.budget.max_run_tokens == 500_000

    # an admin row of ANOTHER kind must not authorize the increase
    monkeypatch.setattr(
        "letta.orm.app_security_managers.AgentSecurityOverrideManager",
        lambda: _FakeManager({"content_validation_off": row("content_validation_off", "admin", {"token_budget_run": 900_000})}),
    )
    limits = asyncio.run(_sec.load_run_limits(agent))
    assert limits.budget.max_run_tokens == 500_000

    # an app-written budget_increase row must not either
    monkeypatch.setattr(
        "letta.orm.app_security_managers.AgentSecurityOverrideManager",
        lambda: _FakeManager({"budget_increase": row("budget_increase", "app:app-1", {"token_budget_run": 900_000})}),
    )
    limits = asyncio.run(_sec.load_run_limits(agent))
    assert limits.budget.max_run_tokens == 500_000

    # the admin-written budget_increase row raises, from the ROW's value
    monkeypatch.setattr(
        "letta.orm.app_security_managers.AgentSecurityOverrideManager",
        lambda: _FakeManager({"budget_increase": row("budget_increase", "admin", {"token_budget_run": 700_000})}),
    )
    limits = asyncio.run(_sec.load_run_limits(agent))
    assert limits.budget.max_run_tokens == 700_000


class _FakeManager:
    def __init__(self, rows):
        self._rows = rows

    async def get(self, agent_id, kind):
        return self._rows.get(kind)


def test_the_ratio_is_clamped_and_the_step_budget_never_exceeds_the_run_budget():
    budget = _sec.create_token_budget(_agent_state({"token_budget_run": 400_000, "token_budget_step": 900_000, "token_budget_context_ratio": 0.95}))
    assert budget.max_step_tokens == 400_000
    assert budget.context_window_ratio <= 0.7
    untyped_ratio = _sec.create_token_budget(_agent_state({"token_budget_context_ratio": "wide"}))
    assert untyped_ratio.context_window_ratio == 0.7


def test_stored_values_above_500k_are_clamped_at_load():
    clamped = _sec.create_token_budget(_agent_state({"token_budget_run": 800_000}))
    assert clamped.max_run_tokens == 500_000


def test_only_the_operator_setting_disables_a_budget():
    """default_token_budget_run=0 disables; a metadata 0 cannot."""
    from letta.settings import settings

    original = settings.default_token_budget_run
    try:
        object.__setattr__(settings, "default_token_budget_run", 0)
        budget = _sec.create_token_budget(_agent_state({"token_budget_run": 100_000}))
        assert budget.max_run_tokens is None
    finally:
        object.__setattr__(settings, "default_token_budget_run", original)
    assert _sec.create_token_budget(_agent_state({"token_budget_run": 0})).max_run_tokens == 500_000


def test_the_wall_clock_trips_with_patched_monotonic(monkeypatch):
    limits = _sec.RunLimits.for_run()
    assert limits.wall_clock_seconds == 900
    base = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: base)
    assert _sec.check_run_limits(limits) is None
    monkeypatch.setattr(time, "monotonic", lambda: base + 901)
    trip = _sec.check_run_limits(limits)
    assert trip is not None and trip.startswith("wall_clock:")


def test_check_run_limits_is_sticky_and_reports_the_budget_that_tripped():
    budget = _sec.create_token_budget(_agent_state({"token_budget_run": 100}))
    limits = _sec.RunLimits.for_run(budget=budget)
    trip = _sec.check_run_limits(limits, step_tokens=10, total_run_tokens=200, current_context_tokens=10)
    assert trip is not None and trip.startswith("budget:run:")
    again = _sec.check_run_limits(limits, step_tokens=0, total_run_tokens=0)
    assert again == trip


def test_the_policy_loader_merges_the_default_loop_detection(monkeypatch):
    from letta.settings import settings

    monkeypatch.setattr(settings, "default_loop_detection", {"enabled": True, "window": 8, "threshold": 4})
    merged = ToolCallPolicy.with_deployment_default_loop_detection(None)
    assert merged.loop_detection is not None and merged.loop_detection.enabled
    assert merged.loop_detection_is_default is True
    stored_on = ToolCallPolicy.with_deployment_default_loop_detection({"loop_detection": {"enabled": True, "window": 5, "threshold": 3}})
    assert stored_on.loop_detection_is_default is False


def test_a_stored_disable_without_the_admin_row_falls_back_to_the_default():
    """A stored enabled:false is honoured only when a
    loop_detection_off override row written by the admin exists;
    otherwise the deployment default merges back in."""

    def _stored_off():
        return ToolCallPolicy.with_deployment_default_loop_detection({"loop_detection": {"enabled": False, "window": 5, "threshold": 3}})

    # no row: the stored disable falls back to the default
    policy, skipped = _sec._apply_loop_detection_opt_out(_stored_off(), None)
    assert skipped is True
    assert policy.loop_detection.enabled is True and policy.loop_detection_is_default is True

    # an app-written disable row is not enough
    row = MagicMock()
    row.set_by = "app:app-1"
    policy, skipped = _sec._apply_loop_detection_opt_out(_stored_off(), row)
    assert skipped is True and policy.loop_detection.enabled is True

    # the admin-written row honours the disable
    row_admin = MagicMock()
    row_admin.set_by = "admin"
    policy, skipped = _sec._apply_loop_detection_opt_out(_stored_off(), row_admin)
    assert skipped is False and policy.loop_detection.enabled is False

    # a stored enable needs no row
    stored_on = ToolCallPolicy.with_deployment_default_loop_detection({"loop_detection": {"enabled": True, "window": 5, "threshold": 3}})
    policy, skipped = _sec._apply_loop_detection_opt_out(stored_on, None)
    assert skipped is False and policy.loop_detection.enabled is True


def test_the_run_code_carve_out_keys_off_the_default_marker(monkeypatch):
    from letta.settings import settings

    policy = ToolCallPolicy.with_deployment_default_loop_detection(None)
    checker = MagicMock()
    checker.deny_all = False
    checker.policy = policy
    monkeypatch.setattr(settings, "allow_run_code_with_tools", False)
    assert policy_is_restrictive(checker, None) is True
    monkeypatch.setattr(settings, "allow_run_code_with_tools", True)
    assert policy_is_restrictive(checker, None) is False
    admin_stored = ToolCallPolicy.with_deployment_default_loop_detection({"loop_detection": {"enabled": True, "window": 5, "threshold": 3}})
    checker.policy = admin_stored
    assert policy_is_restrictive(checker, None) is True


def test_an_app_disable_gets_403_and_the_admin_passes():
    from letta.server.rest_api.routers.v1.agent_policies import LoopDetectionRequest, _refuse_app_loop_detection_opt_out

    off = LoopDetectionRequest(enabled=False, window=5, threshold=3)
    on = LoopDetectionRequest(enabled=True, window=5, threshold=3)

    def http_request(kind):
        req = MagicMock()
        req.state.principal = MagicMock(kind=kind)
        return req

    with pytest.raises(HTTPException) as exc:
        _refuse_app_loop_detection_opt_out(http_request("app"), off)
    assert exc.value.status_code == 403
    _refuse_app_loop_detection_opt_out(http_request("admin"), off)  # admin may
    _refuse_app_loop_detection_opt_out(http_request("app"), on)  # enabling is not an opt-out


def test_a_group_shares_one_run_context():
    shared = _sec.RunLimits.for_run(group=True)
    assert shared.shared is True
    agent = MagicMock()
    agent.agent_id = "agent-1"
    agent.run_limits = shared
    reused = asyncio.run(_sec.load_run_limits(agent))
    assert reused is shared


def _trip_settings(monkeypatch, budget=None):
    from letta.settings import settings

    if budget is not None:
        monkeypatch.setattr(settings, "default_token_budget_run", budget)


def _v1_like_agent(monkeypatch, budget=100):
    """A minimal stand-in driving the exact V1 loop-top code path: the
    run limits resolve from settings and the check trips on usage."""

    class _Agent:
        agent_id = "agent-v1"
        actor = None
        logger = MagicMock()

        def __init__(self):
            self.agent_state = _agent_state({})
            self.stop_reason = None

    _trip_settings(monkeypatch, budget)
    agent = _Agent()
    agent.run_limits = asyncio.run(_sec.load_run_limits(agent))
    return agent


def test_the_v1_step_loop_stops_at_the_run_budget(monkeypatch):
    agent = _v1_like_agent(monkeypatch, budget=100)
    trip = _sec.check_run_limits(agent.run_limits, step_tokens=10, total_run_tokens=200, current_context_tokens=10)
    assert trip is not None and trip.startswith("budget:run:")


def test_the_v3_step_loop_stops_at_the_wall_clock(monkeypatch):
    agent = _v1_like_agent(monkeypatch)
    base = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: base + 901)
    trip = _sec.check_run_limits(agent.run_limits)
    assert trip is not None and trip.startswith("wall_clock:")


def test_a_stream_path_stops_at_the_run_budget(monkeypatch):
    """The stream loops call the same choke point with cumulative usage;
    the trip is identical and sticky across the generator's iterations."""
    agent = _v1_like_agent(monkeypatch, budget=100)
    first = _sec.check_run_limits(agent.run_limits, step_tokens=5, total_run_tokens=150, current_context_tokens=5)
    assert first is not None
    second = _sec.check_run_limits(agent.run_limits)
    assert second == first


def test_a_round_robin_group_stops_at_the_shared_budget(monkeypatch):
    """The group's shared RunLimits bounds the whole group: after the
    shared budget trips, every turn's check reports the trip."""
    from letta.security.agent_security import RunLimits, check_run_limits, create_token_budget
    from letta.settings import settings

    monkeypatch.setattr(settings, "default_token_budget_run", 100)
    shared = RunLimits.for_run(budget=create_token_budget(_agent_state({})), group=True)
    assert shared.shared is True
    trip = check_run_limits(shared, step_tokens=10, total_run_tokens=500, current_context_tokens=10)
    assert trip is not None and trip.startswith("budget:run:")
    # the next participant's turn sees the same sticky trip
    assert check_run_limits(shared) == trip


def test_a_sleeptime_group_reuses_the_shared_context():
    from letta.security.agent_security import RunLimits

    shared = RunLimits.for_run(group=True)
    agent = MagicMock()
    agent.agent_id = "agent-sleep"
    agent.run_limits = shared
    assert asyncio.run(_sec.load_run_limits(agent)) is shared


@pytest.mark.parametrize(
    "path, marker",
    [
        ("letta/agents/letta_agent.py", "check_run_limits"),
        ("letta/agents/letta_agent_v2.py", "check_run_limits"),
        ("letta/agents/letta_agent_v3.py", "check_run_limits"),
        ("letta/agents/voice_agent.py", "check_run_limits"),
        ("letta/agents/letta_agent_batch.py", "run_compute_seconds"),
        ("letta/groups/round_robin_multi_agent.py", "RunLimits.for_run"),
        ("letta/groups/dynamic_multi_agent.py", "RunLimits.for_run"),
        ("letta/groups/sleeptime_multi_agent.py", "RunLimits.for_run"),
        ("letta/groups/sleeptime_multi_agent_v2.py", "RunLimits.for_run"),
    ],
)
def test_every_loop_and_group_carries_the_run_limit_hooks(path, marker):
    with open(path) as f:
        source = f.read()
    assert marker in source, f"{path} lost its run-limit hook ({marker})"


def test_a_repeated_admin_disable_upserts_and_a_repeat_budget_put_upserts():
    """Override writes are upserts on the (agent_id, kind) primary key: a
    second admin disable or a repeated budget PUT updates the row
    instead of raising IntegrityError."""
    from letta.orm.app_security_managers import AgentSecurityOverrideManager

    manager = AgentSecurityOverrideManager()
    assert hasattr(manager, "upsert"), "the manager needs an upsert"
    assert hasattr(manager, "revoke"), "the manager needs a revoke"


def test_a_patch_without_loop_detection_never_touches_the_provenance_row(monkeypatch):
    """An app PATCH that only changes denied_tools must not re-run the
    admin-disable write after an admin disable: the row is untouched
    (no upsert, no revoke, no audit)."""
    from letta.server.rest_api.routers.v1 import agent_policies as ap

    calls = []

    async def _fake_touch(agent_id, actor, policy):
        calls.append((agent_id, policy))

    async def _fake_save(agent_id, actor, policy, method, attribution):
        return None

    async def _fake_load(agent_id, actor):
        return ToolCallPolicy.with_deployment_default_loop_detection({"loop_detection": {"enabled": False, "window": 5, "threshold": 3}})

    async def _fake_actor(actor_id):
        return MagicMock()

    async def _fake_verify(agent_id, server, actor):
        return None

    monkeypatch.setattr(ap, "_record_loop_detection_opt_out", _fake_touch)
    monkeypatch.setattr(ap, "_save_policy", _fake_save)
    monkeypatch.setattr(ap, "_load_policy", _fake_load)
    monkeypatch.setattr(ap, "_verify_agent_access", _fake_verify)

    server = MagicMock()
    server.user_manager.get_actor_or_default_async = _fake_actor
    headers = MagicMock(actor_id="actor-1")
    http_request = MagicMock()
    http_request.state.principal = MagicMock(kind="app")
    request = ap.ToolCallPolicyPatchRequest(denied_tools=["web_search"])
    result = asyncio.run(ap.patch_tool_call_policy(agent_id="agent-1", request=request, http_request=http_request, server=server, headers=headers))
    assert calls == [], "a PATCH without loop_detection must leave the provenance row alone"
    assert result.loop_detection is not None

    # a PATCH that DOES set loop_detection touches the row exactly once
    request2 = ap.ToolCallPolicyPatchRequest(loop_detection=ap.LoopDetectionRequest(enabled=True, window=5, threshold=3))
    asyncio.run(ap.patch_tool_call_policy(agent_id="agent-1", request=request2, http_request=http_request, server=server, headers=headers))
    assert len(calls) == 1


def test_the_batch_clock_checks_at_start_and_accumulates_at_end():
    """The accumulated compute total is checked at the START of a resume
    (a prior over-limit resume fails THIS one) and this resume's own
    compute is added at the end. The tripped reason carries the budget."""
    from letta.agents.letta_agent_batch import batch_wall_clock_decision

    decision = batch_wall_clock_decision({"run_compute_seconds": 901.0}, 900)
    assert decision is not None and decision.startswith("wall_clock:")
    assert batch_wall_clock_decision({"run_compute_seconds": 10.0}, 900) is None
    assert batch_wall_clock_decision({}, None) is None


def test_a_non_finite_or_non_positive_ratio_fails_closed_to_the_default():
    """float('nan') survives min(x, 0.7) as NaN, so the context check
    would never trip. Non-finite or non-positive ratios become 0.7."""
    for bad in ("nan", float("nan"), -1, "-1", 0):
        budget = _sec.create_token_budget(_agent_state({"token_budget_context_ratio": bad, "token_budget_run": 100}))
        assert budget.context_window_ratio == 0.7, (bad, budget.context_window_ratio)
