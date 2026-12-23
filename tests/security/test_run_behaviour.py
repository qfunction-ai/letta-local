"""How a run behaves at its edges: the operator's budget, the app's own
context limit, the admin's budget increase, and a background run whose
Redis goes away."""

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import letta.security.agent_security as _sec


def _agent(metadata, context_window=100_000):
    return SimpleNamespace(id="agent-1", metadata=metadata, llm_config=SimpleNamespace(context_window=context_window))


@pytest.fixture()
def the_operator_allows_two_million(monkeypatch):
    from letta.settings import settings

    monkeypatch.setattr(settings, "default_token_budget_run", 2_000_000)


@pytest.mark.parametrize(
    "the_metadata, the_budget",
    [({}, 2_000_000), ({"token_budget_run": 1_500_000}, 1_500_000), ({"token_budget_run": 9_000_000}, 2_000_000)],
)
def test_the_operators_run_budget_is_the_ceiling(the_operator_allows_two_million, the_metadata, the_budget):
    assert _sec.create_token_budget(_agent(the_metadata)).max_run_tokens == the_budget


@pytest.mark.parametrize(
    "the_metadata, is_explicit",
    [
        ({}, False),
        ({"token_budget_context_ratio": 0.3}, True),
        ({"token_budget_context_ratio": 0.69}, True),
        # not lower than the default, or not usable: the default applies
        ({"token_budget_context_ratio": 0.7}, False),
        ({"token_budget_context_ratio": 0.95}, False),
        ({"token_budget_context_ratio": "wide"}, False),
        ({"token_budget_context_ratio": float("nan")}, False),
        ({"token_budget_context_ratio": 0}, False),
        ({"token_budget_context_ratio": 10**400}, False),
    ],
)
def test_only_a_usable_ratio_counts_as_the_apps_own_limit(the_metadata, is_explicit):
    the_budget = _sec.create_token_budget(_agent(the_metadata), compaction_trigger=90_000)
    assert the_budget.context_ratio_is_explicit is is_explicit
    # the default waits for compaction, the app's own limit does not
    the_decision = the_budget.check(step_tokens=0, total_run_tokens=75_000, current_context_tokens=75_000)
    assert the_decision.exceeded is is_explicit


@pytest.mark.parametrize("the_route", ["set_run_budget_increase", "revoke_run_budget_increase"])
def test_the_budget_increase_reaches_an_agent_of_any_organization(the_route):
    import letta.server.rest_api.routers.v1.agent_policies as _ap

    the_server = MagicMock()
    the_server.user_manager.get_actor_or_default_async = AsyncMock(return_value=SimpleNamespace(id="user-admin", organization_id="org-admin"))
    # looked up as the admin's own agent, it does not exist
    the_server.agent_manager.get_agent_by_id_async = AsyncMock(side_effect=LookupError("not in the admin's organization"))
    the_request = SimpleNamespace(state=SimpleNamespace(principal=SimpleNamespace(kind="admin")))
    the_arguments = [the_request, the_server, SimpleNamespace(actor_id="user-admin")]
    if the_route.startswith("set"):
        the_arguments.insert(0, _ap.RunBudgetIncreaseRequest(token_budget_run=700_000))
    with (
        patch("letta.orm.app_security_managers.AgentSecurityOverrideManager") as the_overrides,
        patch("letta.security.audit.AuditLogger") as the_audit,
        patch.object(_ap, "_resolve_agent_at_deployment_scope", new=AsyncMock(return_value="org-of-the-app")),
    ):
        the_overrides.return_value.upsert = AsyncMock(return_value=SimpleNamespace(value={"token_budget_run": 700_000}, set_by="admin"))
        the_overrides.return_value.revoke = AsyncMock()
        the_audit.return_value.log = AsyncMock()
        asyncio.run(getattr(_ap, the_route)(f"agent-{uuid.uuid4()}", *the_arguments))
    # the event belongs to the organization that owns the agent
    assert the_audit.return_value.log.await_args.kwargs["organization_id"] == "org-of-the-app"


def _vllm(is_on=True, **settings):
    from letta.schemas.llm_config import LLMConfig
    from letta.schemas.model import VLLMModelSettings

    the_config = LLMConfig(model="a-model", model_endpoint_type="vllm", model_endpoint="http://x", context_window=32_000, enable_reasoner=is_on)
    return the_config.model_copy(update=VLLMModelSettings(**settings)._to_legacy_config_params())


def test_vllm_effort_none_turns_thinking_off_and_silence_changes_nothing():
    assert _vllm(reasoning={"reasoning_effort": "none"}).enable_reasoner is False
    assert _vllm(reasoning={"reasoning_effort": "high"}).enable_reasoner is True
    assert _vllm(temperature=0.2).enable_reasoner is True
    assert _vllm(is_on=False, temperature=0.2).enable_reasoner is False


@pytest.mark.parametrize("is_on", [True, False])
def test_vllm_settings_read_back_what_is_true_and_can_be_written_back(is_on):
    the_config = _vllm(reasoning={"reasoning_effort": "high" if is_on else "none"})
    the_settings = the_config._to_model_settings()
    assert (the_settings.reasoning.reasoning_effort != "none") is is_on
    assert the_config.model_copy(update=the_settings._to_legacy_config_params()).enable_reasoner is is_on


class _TheRedisThatGoesAway:
    """Works for the first writes, then fails, then comes back."""

    def __init__(self, the_failures):
        self.the_writes = []
        self.the_failures = the_failures
        self.the_lock_is_held = True

    def _is_it_here(self):
        if self.the_writes and self.the_failures > 0:
            self.the_failures -= 1
            raise ConnectionError("the-private-text")

    async def write_chunk(self, run_id, data, is_complete=False):
        self._is_it_here()
        self.the_writes.append(data)

    async def start(self):
        pass

    async def stop(self):
        self._is_it_here()

    async def mark_complete(self, run_id):
        await self.write_chunk(run_id, "data: [DONE]\n\n", True)

    async def release_conversation_lock(self, conversation_id, token=None):
        # the real client logs its own failure and answers False
        try:
            self._is_it_here()
        except ConnectionError:
            return False
        self.the_lock_is_held = False
        return True


@pytest.mark.parametrize("the_failures", [1, 2, 3, 6])
@pytest.mark.parametrize("the_turn", ["goes_on", "is_cancelled"])
def test_a_background_run_ends_although_redis_went_away(monkeypatch, the_failures, the_turn):
    import letta.server.rest_api.redis_stream_manager as the_module
    from letta.server.rest_api.streaming_response import RunCancelledException

    monkeypatch.setattr(the_module, "REDIS_RETRY_SECONDS", 0)
    the_redis = _TheRedisThatGoesAway(the_failures)
    monkeypatch.setattr(the_module, "RedisSSEStreamWriter", lambda the_client: the_redis)
    the_runs = MagicMock()
    the_runs.update_run_by_id_async = AsyncMock()
    is_closed = []

    async def _the_turn():
        try:
            yield 'data: {"message_type": "assistant_message", "content": "one"}\n\n'
            if the_turn == "is_cancelled":
                raise RunCancelledException("run-1")
            yield 'data: {"message_type": "assistant_message", "content": "two"}\n\n'
        finally:
            is_closed.append(True)

    asyncio.run(
        the_module.create_background_stream_processor(
            stream_generator=_the_turn(),
            redis_client=the_redis,
            run_id="run-1",
            run_manager=the_runs,
            actor=SimpleNamespace(id="user-1"),
            conversation_id="conv-1",
            lock_token="token-1",
        )
    )
    assert is_closed
    the_update = the_runs.update_run_by_id_async.await_args.kwargs["update"]
    assert the_update.status == "failed"
    # the app reads the run and its stream, and the error names our Redis
    assert "the-private-text" not in f"{the_update.metadata} {the_redis.the_writes}"
    assert the_redis.the_writes[-1] == "data: [DONE]\n\n", "a reader that comes back would wait for ever"
    assert not the_redis.the_lock_is_held, "the conversation stays locked"


def test_the_shutdown_waits_for_the_turns_that_are_still_ending():
    import letta.services.streaming_service as the_module

    async def _go():
        the_ends = []

        async def _an_end():
            await asyncio.sleep(0.1)
            the_ends.append(True)

        the_task = asyncio.create_task(the_module._shielded(_an_end()))
        await asyncio.sleep(0)
        await the_module.wait_for_the_pending_releases()
        assert the_ends
        await the_task

    asyncio.run(_go())


def _an_open_turn():
    """A turn that never ends by itself, and the list that says when it was closed."""
    is_closed = []

    async def _turn():
        try:
            while True:
                yield 'data: {"message_type": "assistant_message", "content": "one"}\n\n'
        finally:
            is_closed.append(True)

    return _turn(), is_closed


def _wrapped(the_wrapper, the_turn):
    from letta.server.rest_api.streaming_response import add_keepalive_to_stream, cancellation_aware_stream_wrapper
    from letta.services.streaming_service import StreamingService, prepend_initial_run_ping

    if the_wrapper == "ping":
        return prepend_initial_run_ping(the_turn, "run-1")
    if the_wrapper == "cancellation":
        return cancellation_aware_stream_wrapper(the_turn, MagicMock(), "run-1", MagicMock(), cancellation_check_interval=1000)
    if the_wrapper == "keepalive":
        return add_keepalive_to_stream(the_turn, "run-1")
    return StreamingService._create_sse_lifecycle_stream(MagicMock(), the_turn, route_class="r")


@pytest.mark.parametrize("the_chunks", [1, 3])
@pytest.mark.parametrize("the_wrapper", ["ping", "cancellation", "keepalive", "metrics"])
def test_closing_a_wrapped_stream_closes_the_turn_at_once(the_wrapper, the_chunks):
    """The turn frees its conversation in its own `finally`. It is held
    here, so the garbage collector can't do the work."""

    async def _go():
        the_turn, is_closed = _an_open_turn()
        # a generator that never started has no `finally` to run
        await the_turn.__anext__()
        the_stream = _wrapped(the_wrapper, the_turn)
        for _ in range(the_chunks):
            await the_stream.__anext__()
        # the keepalive reader is waiting for room in its queue by now
        await asyncio.sleep(0.05)
        await asyncio.wait_for(the_stream.aclose(), timeout=5)
        assert is_closed, "the turn is still open"

    asyncio.run(_go())


def test_a_client_that_leaves_while_the_server_sends_ends_the_turn():
    """The cancellation lands in `send`, outside every generator."""
    from letta.services.streaming_service import _ClosingStreamingResponse

    async def _go():
        the_turn, is_closed = _an_open_turn()

        async def _the_surface():
            async for a_chunk in the_turn:
                yield a_chunk

        is_blocked = asyncio.Event()

        async def _send(the_message):
            if the_message.get("body"):
                is_blocked.set()
                await asyncio.sleep(3600)

        the_surface = _the_surface()
        the_response = _ClosingStreamingResponse(the_surface, media_type="text/event-stream", the_turn=the_turn)
        the_task = asyncio.create_task(the_response.stream_response(_send))
        await is_blocked.wait()
        the_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await the_task
        await asyncio.sleep(0.05)
        assert is_closed, "the turn is still open"

    asyncio.run(_go())
