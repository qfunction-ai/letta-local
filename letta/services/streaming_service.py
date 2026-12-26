import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional, Union
from uuid import uuid4

from fastapi.responses import StreamingResponse
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice as CompletionChoice
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from letta.agents.agent_loop import AgentLoop
from letta.agents.base_agent_v2 import BaseAgentV2
from letta.constants import REDIS_RUN_ID_PREFIX
from letta.data_sources.redis_client import AsyncRedisClient, NoopAsyncRedisClient, get_redis_client, the_lock_value
from letta.errors import (
    ConversationBusyError,
    LettaError,
    LettaInvalidArgumentError,
    LettaServiceUnavailableError,
    LLMAuthenticationError,
    LLMEmptyResponseError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    PendingApprovalError,
    SystemPromptTokenExceededError,
)
from letta.helpers.datetime_helpers import get_utc_timestamp_ns
from letta.llm_api.time_limit import is_the_runs_limit
from letta.log import get_logger
from letta.otel.context import get_ctx_attributes
from letta.otel.metric_registry import MetricRegistry
from letta.schemas.agent import AgentState
from letta.schemas.enums import AgentType, MessageStreamStatus, RunStatus
from letta.schemas.job import LettaRequestConfig
from letta.schemas.letta_message import AssistantMessage, LettaErrorMessage, LettaPing, MessageType
from letta.schemas.letta_message_content import TextContent
from letta.schemas.letta_request import ClientToolSchema, LettaStreamingRequest
from letta.schemas.letta_response import LettaResponse
from letta.schemas.letta_stop_reason import LettaStopReason, StopReasonType
from letta.schemas.message import MessageCreate
from letta.schemas.provider_trace import BillingContext
from letta.schemas.run import Run as PydanticRun, RunUpdate
from letta.schemas.usage import LettaUsageStatistics
from letta.schemas.user import User
from letta.server.rest_api.redis_stream_manager import create_background_stream_processor, redis_sse_stream_generator
from letta.server.rest_api.streaming_response import (
    RunCancelledException,
    StreamingResponseWithStatusCode,
    add_keepalive_to_stream,
    cancellation_aware_stream_wrapper,
    close_stream,
    get_cancellation_event_for_run,
)
from letta.server.rest_api.utils import capture_sentry_exception
from letta.services.conversation_manager import ConversationManager
from letta.services.error_words import the_sentence
from letta.services.lock_renewal import TheRenewal, as_the_agent_is_now, take_the_lock
from letta.services.run_manager import RunManager
from letta.settings import model_settings, settings
from letta.utils import safe_create_task

logger = get_logger(__name__)


def _merge_security_flags(update: RunUpdate, agent_loop) -> RunUpdate:
    """v0.16.33: durable flag surface — merge accumulated security flags
    into run metadata at EVERY finalization path (a poisoned run that
    then fails or is cancelled is the forensically important case).
    THE one definition (agents.py imports this; the v0.16.32 local
    closures there are replaced)."""
    flags = getattr(agent_loop, "_security_flags", None)
    if flags:
        md = dict(update.metadata or {})
        md["security_flags"] = flags
        update.metadata = md
    return update


def _the_otid_hash_of(lock_holder_value: str) -> str:
    """The otid hash in a lock's value.

    The lock's value is the random token and (when the caller passed
    one) the otid hash, separated by a "|". The DEDUPLICATION compares
    the otid hash; the RELEASE compares the random token.
    """
    if not lock_holder_value:
        return ""
    return lock_holder_value.split("|", 1)[1] if "|" in lock_holder_value else ""


def derive_request_token(otids: list[str]) -> str:
    """
    Derive a request token from all message otids for deduplication.

    This ensures that two requests with different message combinations get
    different lock tokens, even if they share the same first message.

    Args:
        otids: List of otids from all messages in the request

    Returns:
        A hash of all otids, or a random UUID if no otids provided
    """
    if not otids:
        return str(uuid4())
    combined = "|".join(otids)
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


async def _the_run_belongs_to_the_caller(
    run_id: str,
    organization_id: Optional[str] = None,
    principal_id: Optional[str] = None,
) -> bool:
    """Whether the run belongs to the caller's organization and
    principal.

    The mapping is scoped, so the lookup cannot find another tenant's
    run - but the run is checked too, because a mapping can outlive
    the scope it was written under (a stale key, a run that was
    reassigned).

    A run that cannot be read is not the caller's.
    """
    try:
        from sqlalchemy import select

        from letta.orm.run import Run as RunModel
        from letta.server.db import db_registry

        async with db_registry.async_session() as session:
            row = (
                await session.execute(select(RunModel).where(RunModel.id == run_id))
            ).scalar_one_or_none()
            if row is None:
                return False
            if organization_id and row.organization_id and row.organization_id != organization_id:
                return False
            if principal_id and getattr(row, "principal_id", None) and row.principal_id != principal_id:
                return False
            return True
    except Exception:
        # the run cannot be checked, so it is not the caller's
        return False


def _the_background_still_writes_its_update(run, run_status) -> bool:
    """Whether a BACKGROUND turn's setup still writes its run update.

    The background processor owns the lock from the moment it starts,
    so the setup's finally must not write a TERMINAL update: a
    terminal one would release the lock while the turn is still
    running.

    The NON-TERMINAL 'running' update IS written: a run that stayed
    'created' would not show as running, and a non-terminal update
    never releases the lock.
    """
    if run is None:
        return False
    return run_status == RunStatus.running


async def _the_approval_pre_check(agent_id: str, conversation_id: Optional[str], actor, is_surface: bool = False) -> None:
    """Refuse a turn while the conversation is waiting for an approval.

    The check reads the CONVERSATION's pending approval - not the
    agent's - and it runs BEFORE the run is created, so the refusal
    names nothing that does not exist yet and the lock is released by
    the caller's finally.

    A caller that is refused gets a 409 that says the run is waiting
    for an approval, and a header that says not to retry.

    It runs ONLY for the surface. The native conversation route shares
    this code, and it must be able to ANSWER an approval and to
    deliver a client-side tool result - so a check that refuses every
    turn on a paused conversation would make it unresumable.
    """
    from letta.errors import PendingApprovalError

    if not is_surface:
        # the native route: it answers approvals and delivers tool
        # results, so the check does not run there at all
        return

    if conversation_id is None:
        # the agent-direct path: the agent's own pending approval is
        # the agent's business, and the native route clears it
        return

    # the conversation's LAST message, read through the loop's own
    # reader: the conversation's messages, and the role on them
    from letta.services.conversation_manager import ConversationManager

    the_messages = await ConversationManager().get_messages_for_conversation(
        conversation_id=conversation_id,
        actor=actor,
    )
    if not the_messages:
        return

    # The LAST message is an approval REQUEST and no answer yet: the
    # conversation is waiting for a human.
    #
    # The helper `_maybe_get_approval_messages` looks for a request
    # AND an answer together, so it returns (None, None) exactly in
    # the case the check is for. The last message's own role is the
    # test.
    the_last = the_messages[-1]
    if the_last.is_approval_request():
        raise PendingApprovalError(pending_request_id=the_last.id)


async def _recover_the_duplicate_request(
    redis_client,
    request,
    request_token: str,
    lock_key: str,
    actor,
    principal_id: Optional[str],
    conversation_id: Optional[str],
    scope: str,
):
    """Recover a same-otid retry, under the scope the caller derived.

    The recovery reads under the scope the mapping was written under,
    and the scope is the caller's own - so the two cannot drift apart.
    The call is a FUNCTION, so a case can drive it and check the scope
    it is called with.
    """
    return await try_recover_duplicate_request(
        redis_client=redis_client,
        request_token=request_token,
        lock_key=lock_key,
        include_pings=request.include_pings,
        organization_id=actor.organization_id,
        principal_id=principal_id,
        conversation_id=conversation_id,
        scope=scope,
    )


# The release tasks that are still running. A strong reference keeps
# them from being garbage collected while they finish.
_the_pending_releases = set()


def _a_release_ended(the_task) -> None:
    """Log a failure here: a cancelled `shield` drops the exception, so
    the caller may never see it.

    The TYPE only, and NOT the traceback: the traceback carries the
    exception's text, and the text is the provider's.
    """
    _the_pending_releases.discard(the_task)
    if not the_task.cancelled() and the_task.exception() is not None:
        the_name = type(the_task.exception()).__name__
        logger.error(f"the end of a turn was not recorded, or its lock not released ({the_name})")


async def _shielded(the_coro):
    """Await the coroutine, even if this scope is cancelled.

    A client that disconnects cancels the generator, and a cancelled
    await never completes - so a release awaited plainly would be
    abandoned and the lock would sit for its whole TTL. The shielded
    scope lets the release finish.
    """
    the_task = asyncio.ensure_future(the_coro)
    _the_pending_releases.add(the_task)
    the_task.add_done_callback(_a_release_ended)
    try:
        await asyncio.shield(the_task)
    except asyncio.CancelledError:
        # the scope was cancelled: the release keeps running, and the
        # cancellation is passed on. The task is NOT awaited again -
        # under Starlette's anyio task group the cancellation is
        # delivered again, and a second plain await would cancel the
        # release itself.
        raise
    except Exception:
        # the release is best-effort: a failure here must not fail
        # the turn, and the lock's TTL is the backstop. The task's own
        # callback logs it.
        pass


class _ClosingStreamingResponse(StreamingResponse):
    """Ends the turn when the client leaves while a chunk is being sent.

    That cancellation lands in `send`, outside the generators: they stay
    suspended at their `yield`, and the turn would keep its conversation
    locked and its model connection open.
    """

    def __init__(self, *args, the_turn, **kwargs):
        super().__init__(*args, **kwargs)
        self._the_turn = the_turn

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await _shielded(self._the_close())

    async def _the_close(self) -> None:
        try:
            await close_stream(self.body_iterator)
        finally:
            await close_stream(self._the_turn)


async def wait_for_the_pending_releases(the_seconds: float = 10) -> None:
    """At shutdown: let the turns whose clients left write their end, or
    their conversations stay locked after the restart."""
    if _the_pending_releases:
        await asyncio.wait(set(_the_pending_releases), timeout=the_seconds)


async def _the_end_of_the_turn(
    redis_client, lock_key: Optional[str], lock_token: Optional[str], the_update, the_renewal: Optional[TheRenewal] = None
) -> None:
    """The run's final update. If it fails, the lock is still released.

    The update releases the lock itself, so a failed one would leave the
    conversation locked for the lock's whole TTL.
    """
    try:
        if the_renewal is not None:
            await the_renewal.ends()
        await the_update
    except Exception:
        if lock_key and lock_token:
            await _release_the_conversation_lock(redis_client, lock_key, lock_token)
        raise


async def _release_the_conversation_lock(redis_client, lock_key: str, lock_token: str) -> None:
    """Release the conversation lock, if this caller still holds it.

    The lock is released on the paths where no run update will do it:
    the runs are not tracked, the run was never created, or it has no
    status yet. The release is token-checked, so a holder that already
    gave the lock up does not delete the next holder's.
    """
    try:
        await redis_client.release_conversation_lock(lock_key, token=lock_token)
    except asyncio.CancelledError:
        # the caller was cancelled: the release did not happen, and
        # the lock sits for its TTL. The shield around the call is
        # what stops this.
        raise
    except Exception as the_error:
        # the release is best-effort: a failure here must not fail
        # the turn, and the lock's TTL is the backstop.
        #
        # The TYPE only, and NOT the traceback: the traceback carries
        # the exception's text, and the text is the provider's.
        logger.error(f"the conversation lock could not be released ({type(the_error).__name__})")


def _the_scope_of_this_request(agent_id: str, conversation_id: Optional[str] = None) -> str:
    """The scope a request's mapping is written and read under.

    ONE rule, used by every writer and every reader: on the
    agent-direct path the scope is the AGENT's id, whatever the
    conversation was; on the conversation path it is the conversation's
    id.

    The lock key is NOT the scope: the agent-direct routes do not lock,
    so their lock key is None - and a scope derived from it was the
    placeholder "-", while the readers used the agent's id. So the
    mapping was written under "-" and read under the agent id, and the
    recovery never found the run.

    This is a function, not an expression inside the service, so that
    the writers, the readers and the tests all use THE SAME one.
    """
    if conversation_id is not None:
        return str(conversation_id)
    return str(agent_id or "-")


def _the_agent_direct_scope(agent_id: str, conversation_id: Optional[str] = None) -> str:
    """The scope of an AGENT-DIRECT run's mapping.

    ONE rule, used by every writer and every reader: on the
    agent-direct path the scope is the AGENT's id, whatever the
    conversation was. The writers used the conversation (which is None
    on that path, and was stored as "-") and the readers fell back to
    the lock key (the agent id), so a write and its read were in
    DIFFERENT scopes and the recovery never found the run.

    The conversation path is not affected: there the scope is the
    conversation's id, and this helper is not used.
    """
    return str(agent_id or conversation_id or "-")


async def try_recover_duplicate_request(
    redis_client: "AsyncRedisClient",
    request_token: str,
    lock_key: str,
    include_pings: bool = False,
    organization_id: Optional[str] = None,
    principal_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    scope: Optional[str] = None,
) -> Optional[StreamingResponse]:
    """
    Check if an existing run already exists for this request token (same otid retry).
    If so, return a stream attached to the existing run as a read-only reader.
    Called BEFORE lock acquisition so duplicate requests never touch the lock.

    Args:
        redis_client: The Redis client
        request_token: Hash of all message otids
        lock_key: The conversation/agent ID used as lock key
        include_pings: Whether to add keepalive pings to the stream

    Returns:
        StreamingResponse if recovery succeeded, None otherwise
    """
    # The scope the mapping was written under. The caller knows it -
    # it is the ONE rule's: the conversation's id on the conversation
    # path, and the AGENT's id on the agent-direct path. The lock key
    # is NOT the scope: the agent-direct routes do not lock, so their
    # lock key is None, and a scope derived from it was the fallback
    # "-", while the writers used the agent id. So the mapping was
    # written under "-" and read under the agent id.
    the_scope = scope if scope is not None else _the_scope_of_this_request(lock_key, conversation_id)
    existing_run_id = await redis_client.get_run_id_by_otid(
        request_token,
        organization_id=organization_id,
        conversation_id=the_scope,
        principal_id=principal_id,
        namespace="request",
    )
    if not existing_run_id:
        return None

    # The mapping is scoped, and the run itself is checked: the run
    # must belong to the caller's organization and to the caller's
    # principal. Without this a client that reused (or knew) another
    # user's otids would be handed that user's stream.
    if not await _the_run_belongs_to_the_caller(
        existing_run_id,
        organization_id=organization_id,
        principal_id=principal_id,
    ):
        logger.warning(
            "The duplicate-request recovery found a run that does not belong to the caller; the run is not streamed (run_id=%s)",
            existing_run_id,
        )
        return None

    logger.info(
        f"Recovering from duplicate request: returning stream for existing run_id={existing_run_id} "
        f"(request_token={request_token}, lock_key={lock_key})"
    )
    stream = redis_sse_stream_generator(
        redis_client=redis_client,
        run_id=existing_run_id,
    )
    if include_pings and settings.enable_keepalive:
        stream = add_keepalive_to_stream(stream, keepalive_interval=settings.keepalive_interval, run_id=existing_run_id)
    return StreamingResponseWithStatusCode(stream, media_type="text/event-stream")


async def enrich_conversation_busy_error(
    redis_client: "AsyncRedisClient",
    error: ConversationBusyError,
    organization_id: Optional[str] = None,
    principal_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
) -> ConversationBusyError:
    """
    Enrich a ConversationBusyError with the run_id of the lock holder if available.

    Args:
        redis_client: The Redis client
        error: The original ConversationBusyError
        organization_id: the caller's organization (the mapping is scoped)
        principal_id: the caller's principal
        conversation_id: the conversation the request is on

    Returns:
        A new ConversationBusyError with run_id populated if found
    """
    existing_run_id = None
    if error.lock_holder_token:
        # the lock's value is the RANDOM token and the otid hash, and
        # the mapping is keyed by the HASH - so the hash part is what
        # is looked up
        otid_hash = _the_otid_hash_of(error.lock_holder_token)
        if otid_hash:
            existing_run_id = await redis_client.get_run_id_by_otid(
                otid_hash,
                organization_id=organization_id,
                conversation_id=conversation_id,
                principal_id=principal_id,
                namespace="request",
            )
    return ConversationBusyError(
        conversation_id=error.conversation_id,
        lock_holder_token=error.lock_holder_token,
        run_id=existing_run_id,
    )


async def prepend_initial_run_ping(
    stream_generator: AsyncIterator[str | bytes],
    run_id: str,
) -> AsyncIterator[str | bytes]:
    """
    Emit an immediate run_id-bearing ping before the first stream chunk.

    Device/listener mode currently waits for the first chunk that exposes run_id
    before it can attach the run. Prepending a ping lets clients bind earlier
    without changing the streaming schema surface.
    """
    try:
        yield (
            "data: "
            + LettaPing(
                id=f"ping-{uuid4()}",
                date=datetime.now(timezone.utc),
                run_id=run_id,
            ).model_dump_json()
            + "\n\n"
        )
        async for chunk in stream_generator:
            yield chunk
    except GeneratorExit:
        await close_stream(stream_generator)
        raise
    except RunCancelledException as e:
        # Forward cancellation to the inner generator so its handler fires
        # (sets saw_done, run_status=None, emits [DONE]) before the finally block.
        # Without this, aclose() sends GeneratorExit which skips the handler and
        # causes the finally block to mark the run as "failed" instead of "cancelled".
        try:
            await stream_generator.athrow(e)
        except (StopAsyncIteration, RunCancelledException):
            pass
        # It is suspended at its [DONE] now. Closing it runs its finally,
        # and the finally releases the conversation's lock.
        await stream_generator.aclose()
        raise


class StreamingService:
    """
    Service for managing agent streaming responses.
    Handles run creation, stream generation, error handling, and format conversion.
    """

    def __init__(self, server):
        """
        Initialize the streaming service.

        Args:
            server: The SyncServer instance for accessing managers and services
        """
        self.server = server
        self.runs_manager = RunManager() if settings.track_agent_run else None

    async def create_agent_stream(
        self,
        agent_id: str,
        actor: User,
        request: LettaStreamingRequest,
        run_type: str = "streaming",
        conversation_id: Optional[str] = None,
        should_lock: bool = False,
        billing_context: "BillingContext | None" = None,
        openai_responses_websocket: bool = False,
        attribution=None,
        principal_id: Optional[str] = None,
        discarded_turn_counts: Optional[Dict[str, int]] = None,
    ) -> tuple[Optional[PydanticRun], Union[StreamingResponse, LettaResponse]]:
        """
        Create a streaming response for an agent.

        Args:
            agent_id: The agent ID to stream from
            actor: The user making the request
            request: The LettaStreamingRequest containing all request parameters
            run_type: Type of run for tracking
            conversation_id: Optional conversation ID for conversation-scoped messaging
            should_lock: If True and conversation_id is None, use agent_id as lock key

        Args:
            principal_id: the storage form of the request's principal
                ('admin', 'app:<app_id>', or None). The native
                non-streaming path records it on the run, so the
                resumed work can be checked against a revoked or
                detached app. Without it the resume builds
                NO_API_PRINCIPAL and the revoked-app checks are
                skipped.

        Returns:
            Tuple of (run object or None, streaming response)
        """
        request_start_timestamp_ns = get_utc_timestamp_ns()
        MetricRegistry().user_message_counter.add(1, get_ctx_attributes())

        # get redis client
        redis_client = await get_redis_client()

        # load agent and check eligibility
        agent = await self.server.agent_manager.get_agent_by_id_async(
            agent_id,
            actor,
            include_relationships=["memory", "multi_agent_group", "sources", "tool_exec_environment_variables", "tools", "tags"],
        )

        agent._llm_timeout_seconds = request.llm_timeout_seconds

        # Apply conversation-level model override if set (lower priority than request override)
        if conversation_id and not request.override_model:
            conversation = await ConversationManager().get_conversation_by_id(
                conversation_id=conversation_id,
                actor=actor,
            )
            if conversation.model:
                conversation_llm_config = await self.server.get_llm_config_from_handle_async(
                    actor=actor,
                    handle=conversation.model,
                    # Preserve the agent's context window (capped at the new model's max).
                    # Without this, the context window resets to the model/global default.
                    context_window_limit=agent.llm_config.context_window,
                )
                if conversation.model_settings is not None:
                    update_params = conversation.model_settings._to_legacy_config_params()
                    # Don't clobber max_tokens with the Pydantic default when the caller
                    # didn't explicitly provide max_output_tokens.
                    if "max_output_tokens" not in conversation.model_settings.model_fields_set:
                        update_params.pop("max_tokens", None)
                    conversation_llm_config = conversation_llm_config.model_copy(update=update_params)
                agent = agent.model_copy(update={"llm_config": conversation_llm_config})

        # Handle model override if specified in the request
        if request.override_model:
            override_llm_config = await self.server.get_llm_config_from_handle_async(
                actor=actor,
                handle=request.override_model,
            )
            # Create a copy of agent state with the overridden llm_config
            agent = agent.model_copy(update={"llm_config": override_llm_config})

        model_compatible_token_streaming = self._is_token_streaming_compatible(agent, is_answered_whole=request._is_answered_whole)
        route_class = "background" if request.background else "foreground"

        # Determine lock key: use conversation_id if provided, else agent_id if should_lock
        #
        # The agent-direct routes do NOT lock (they are not conversation
        # routes), so `lock_key` was None there - and the scope that
        # every writer and every reader derives from it was then the
        # fallback "-", while the readers used the AGENT's id. So the
        # mapping was written under "-" and read under the agent id, and
        # the recovery never found it.
        #
        # The lock key and the SCOPE are different things: the lock is
        # only taken when the route asks for one, but the scope is
        # always the agent's id on the agent-direct path. So the scope
        # is derived from the agent id directly, and the lock key
        # keeps its own rule.
        lock_key = conversation_id if conversation_id else (agent_id if should_lock else None)
        the_scope_of_this_request = _the_scope_of_this_request(agent_id, conversation_id)

        # Collect all otids from messages for request deduplication
        # Each message has an otid (auto-generated if not provided)
        message_otids = [msg.otid for msg in request.messages if msg.otid]

        # Derive a request token from ALL message otids for deduplication
        # This ensures requests with different message combinations get different tokens
        request_token = derive_request_token(message_otids)

        # The lock's token is SERVER-RANDOM: it proves the caller
        # holds the lock, so it must be unique per acquisition. The
        # request token (the hash of the client's otids) is for
        # DEDUPLICATION and is not unique - two acquisitions with the
        # same otids share it, and one holder's release could then
        # delete the other's lock.
        #
        # It is assigned HERE, before the acquire: the acquire is
        # conditional (no redis, no lock key), and the token is still
        # needed on the paths that release the lock.
        lock_token = str(uuid4())

        # The same-otid recovery runs on BOTH paths: the agent-direct
        # routes do not lock, but a same-otid retry there still has to
        # find its own run. The scope is the ONE rule's, and it is the
        # agent's id on the agent-direct path.
        if not isinstance(redis_client, NoopAsyncRedisClient) and request.background and request_token:
            recovery_response = await try_recover_duplicate_request(
                redis_client=redis_client,
                request_token=request_token,
                lock_key=lock_key,
                include_pings=request.include_pings,
                organization_id=actor.organization_id,
                principal_id=principal_id,
                conversation_id=conversation_id,
                scope=the_scope_of_this_request,
            )
            if recovery_response:
                return None, recovery_response

        # Attempt to acquire lock if lock_key is set
        # This prevents concurrent message processing for the same conversation/agent
        #
        # The lock is taken for EVERY client, including the no-Redis
        # one: that client holds the IN-PROCESS lock, which is
        # non-blocking and token-checked. Skipping the lock there -
        # as the tree did - meant a second turn started on a busy
        # conversation.
        if lock_key:
            # Check for existing run BEFORE acquiring the lock.
            # Same-otid retries should never acquire the lock — just read from Redis.
            # Only possible when background=True (Redis-backed streaming).
            if request.background:
                recovery_response = await _recover_the_duplicate_request(
                    redis_client=redis_client,
                    request=request,
                    request_token=request_token,
                    lock_key=lock_key,
                    actor=actor,
                    principal_id=principal_id,
                    conversation_id=conversation_id,
                    scope=the_scope_of_this_request,
                )
                if recovery_response:
                    return None, recovery_response

            admission_wait_start_ns = get_utc_timestamp_ns()
            try:
                await take_the_lock(
                    redis_client,
                    request.messages,
                    actor,
                    conversation_id=lock_key,
                    token=lock_token,
                    # the otid hash travels WITH the lock, so a
                    # same-otid retry can recognise the holder as its
                    # own. The RELEASE is checked against the random
                    # token, not against this one.
                    otid_hash=request_token,
                )

            except ConversationBusyError as e:
                # Second-chance recovery for same-OTID retries that lost the race:
                # The pre-lock check ran before the mapping was stored. The lock holder
                # may still be creating the run (DB insert), so poll briefly for the mapping.
                if request.background and request_token and e.lock_holder_token and _the_otid_hash_of(e.lock_holder_token) == request_token:
                    for _attempt in range(3):
                        recovery_response = await try_recover_duplicate_request(
                            redis_client=redis_client,
                            request_token=request_token,
                            lock_key=lock_key,
                            include_pings=request.include_pings,
                            organization_id=actor.organization_id,
                            principal_id=principal_id,
                            conversation_id=conversation_id,
                            scope=the_scope_of_this_request,
                        )
                        if recovery_response:
                            return None, recovery_response
                        await asyncio.sleep(0.25 * (2**_attempt))  # 250ms, 500ms, 1s
                raise await enrich_conversation_busy_error(
                    redis_client,
                    e,
                    organization_id=actor.organization_id,
                    principal_id=principal_id,
                    # the same scope the writers use
                    conversation_id=the_scope_of_this_request,
                )
            finally:
                # v0.16.33 path-first enumeration: this finally is METRIC-ONLY
                # (admission-wait histogram) — NOT a run-finalization site;
                # no RunUpdate exists here, documented-skip for the security-
                # flag merge (the teaching-app consumer's review finding).
                admission_wait_ms = (get_utc_timestamp_ns() - admission_wait_start_ns) / 1_000_000
                MetricRegistry().request_admission_wait_ms_histogram.record(
                    admission_wait_ms,
                    attributes={"route_class": route_class},
                )
                from letta.monitoring.load_gate import get_load_gate

                get_load_gate().on_admission_wait(admission_wait_ms)

        # create run if tracking is enabled
        run = None
        run_update_metadata = None
        # the exception the turn failed with, so the final update can
        # reduce the metadata to the error's TYPE
        the_failed_with: Optional[BaseException] = None
        # whether the turn failed before the generator was returned
        the_turn_failed = False
        # the run's status, initialised: a cancellation during the
        # setup raises before any branch sets it, and the finally
        # reads it
        run_status = None
        # whether the BACKGROUND processor owns the lock from here on.
        # Once it is started, the turn is running on its own, and the
        # setup's finally must neither release the lock nor write a
        # terminal update: the processor does both, at the end of the
        # turn.
        the_background_owns_the_lock = False
        # initialized so the finally-path's security-flag merge cannot hit
        # an unbound name when the loop load itself fails
        agent_loop = None

        try:
            if lock_key:
                agent = await as_the_agent_is_now(self.server, agent, actor)
                agent._llm_timeout_seconds = request.llm_timeout_seconds

            # The APPROVAL pre-check, on the surface's own path: the
            # lock is taken and the run is NOT yet created, so a pending
            # approval is refused here - with the run's own error, and
            # the lock released by the finally below.
            #
            # The loop's own check reads the conversation's last
            # message AFTER the response has started, and its error is
            # dropped, so the client gets a 200 "stop". Here the
            # refusal happens before anything is streamed.
            # The check runs ONLY for the surface: the run type is
            # the discriminator, because the native conversation route
            # shares this code and must be able to ANSWER an approval.
            await _the_approval_pre_check(
                agent_id,
                conversation_id,
                actor,
                is_surface=(run_type == "openai_chat_completions"),
            )

            if settings.track_agent_run:
                run = await self._create_run(
                    agent_id,
                    request,
                    run_type,
                    actor,
                    conversation_id=conversation_id,
                    principal_id=principal_id,
                    lock_token=lock_token,
                    discarded_turn_counts=discarded_turn_counts,
                )
                await redis_client.set(f"{REDIS_RUN_ID_PREFIX}:{agent_id}", run.id if run else None)

                # the lock token rides in the run's metadata, so every
                # terminal path (the generator's final update, the
                # status update, the cancel) can read it back and
                # release the lock with it
                if run is not None and lock_token:
                    await self.runs_manager.update_run_by_id_async(
                        run_id=run.id,
                        update=RunUpdate(metadata={"conversation_lock_token": lock_token}),
                        actor=actor,
                    )

                # Store request_token -> run_id mapping for duplicate request recovery
                # This allows detecting exact retry vs different request
                # the scope is the ONE rule's: the conversation's id on
                # the conversation path, and the agent's id on the
                # agent-direct path (where the conversation is None).
                # The readers use the same rule.
                the_scope = the_scope_of_this_request
                if request_token:
                    await redis_client.set_otid_run_mapping(
                        request_token,
                        run.id,
                        organization_id=actor.organization_id,
                        conversation_id=the_scope,
                        principal_id=principal_id,
                        namespace="request",
                    )

                # Store each individual otid -> run_id mapping for client convenience
                # Client can use ANY otid from their request to recover the stream
                for otid in message_otids:
                    await redis_client.set_otid_run_mapping(
                        otid,
                        run.id,
                        organization_id=actor.organization_id,
                        conversation_id=the_scope,
                        principal_id=principal_id,
                        namespace="raw",
                    )

            # use agent loop for streaming
            agent_loop = AgentLoop.load(agent_state=agent, actor=actor, principal_id=principal_id, attribution=attribution)

            # create the base stream with error handling
            raw_stream = self._create_error_aware_stream(
                run_type=run_type,
                agent_loop=agent_loop,
                messages=request.messages,
                max_steps=request.max_steps,
                stream_tokens=request.stream_tokens and model_compatible_token_streaming,
                run_id=run.id if run else None,
                use_assistant_message=request.use_assistant_message,
                request_start_timestamp_ns=request_start_timestamp_ns,
                include_return_message_types=request.include_return_message_types,
                actor=actor,
                provider_name=agent.llm_config.model_endpoint_type,
                conversation_id=conversation_id,
                lock_key=lock_key,  # For lock release (may differ from conversation_id)
                lock_token=lock_token,
                lock_value=the_lock_value(lock_token, request_token) if lock_key else None,
                redis_client=redis_client,
                client_tools=request.client_tools,
                client_skills=request.client_skills,
                override_system=request.override_system,
                include_compaction_messages=request.include_compaction_messages,
                billing_context=billing_context,
                route_class=route_class,
                is_background=request.background,
                openai_responses_websocket=openai_responses_websocket,
            )

            if request.include_pings and run:
                raw_stream = prepend_initial_run_ping(raw_stream, run.id)

            # handle background streaming if requested
            if request.background and settings.track_agent_run:
                if isinstance(redis_client, NoopAsyncRedisClient):
                    raise LettaServiceUnavailableError(
                        f"Background streaming requires Redis to be running. "
                        f"Please ensure Redis is properly configured. "
                        f"LETTA_REDIS_HOST: {settings.redis_host}, LETTA_REDIS_PORT: {settings.redis_port}",
                        service_name="redis",
                    )

                # Wrap the agent loop stream with cancellation awareness for background task
                background_stream = raw_stream
                if settings.enable_cancellation_aware_streaming and run:
                    background_stream = cancellation_aware_stream_wrapper(
                        stream_generator=raw_stream,
                        run_manager=self.runs_manager,
                        run_id=run.id,
                        actor=actor,
                        cancellation_event=get_cancellation_event_for_run(run.id),
                    )

                safe_create_task(
                    create_background_stream_processor(
                        stream_generator=background_stream,
                        redis_client=redis_client,
                        run_id=run.id,
                        run_manager=self.server.run_manager,
                        actor=actor,
                        conversation_id=lock_key,  # Use lock_key for lock release
                        # the lock's token: the processor releases the
                        # lock ONLY if this run still holds it
                        lock_token=lock_token,
                    ),
                    label=f"background_stream_processor_{run.id}",
                )

                # the background processor owns the lock from here on:
                # the turn is running on its own, and it releases the
                # lock when it ends. The flag is set AFTER the task is
                # created: if the creation raises, the finally must
                # still update the run and release the lock.
                the_background_owns_the_lock = True
                raw_stream = redis_sse_stream_generator(
                    redis_client=redis_client,
                    run_id=run.id,
                )

            # wrap client stream with cancellation awareness if enabled and tracking runs
            stream = raw_stream
            if settings.enable_cancellation_aware_streaming and settings.track_agent_run and run and not request.background:
                stream = cancellation_aware_stream_wrapper(
                    stream_generator=raw_stream,
                    run_manager=self.runs_manager,
                    run_id=run.id,
                    actor=actor,
                    # the run may be None: the runs are not tracked, or
                    # the run's creation failed. There is no run to
                    # cancel then.
                    cancellation_event=get_cancellation_event_for_run(run.id) if run is not None else None,
                )

            # conditionally wrap with keepalive based on request parameter
            if request.include_pings and settings.enable_keepalive:
                stream = add_keepalive_to_stream(
                    stream,
                    keepalive_interval=settings.keepalive_interval,
                    run_id=run.id if run is not None else None,
                )

            # Track SSE lifecycle metrics on the final stream returned to clients.
            stream = self._create_sse_lifecycle_stream(stream, route_class=route_class)

            result = StreamingResponseWithStatusCode(
                stream,
                media_type="text/event-stream",
            )

            # update run status to running before returning
            if settings.track_agent_run and run:
                # refetch run since it may have been updated by another service
                run = await self.server.run_manager.get_run_by_id(run_id=run.id, actor=actor)
                if run.status == RunStatus.created:
                    run_status = RunStatus.running
                else:
                    # don't override run status if it has already been updated
                    run_status = None

            return run, result

        except PendingApprovalError as e:
            the_turn_failed = True
            if settings.track_agent_run:
                run_update_metadata = {"error": the_sentence(e)}
                run_status = RunStatus.failed
            raise
        except asyncio.CancelledError:
            # the client went away during the setup: the lock is
            # released, because no run update will release it
            the_turn_failed = True
            if settings.track_agent_run:
                run_update_metadata = {"error": "the turn was cancelled"}
                run_status = RunStatus.failed
            raise
        except Exception as e:
            the_turn_failed = True
            the_failed_with = e
            if settings.track_agent_run:
                run_update_metadata = {"error": _the_error_for_the_run(run_type, e)}
                run_status = RunStatus.failed
            raise
        finally:
            if the_background_owns_the_lock:
                # The BACKGROUND processor owns the lock from here on,
                # and it is still running: the setup's finally must
                # not release the lock and must not write a TERMINAL
                # update - the processor does both, when the turn
                # ends.
                #
                # The NON-TERMINAL update is still written: a run that
                # stays 'created' would not show as running, and a
                # non-terminal update never releases the lock.
                if _the_background_still_writes_its_update(run, run_status):
                    await self.server.run_manager.update_run_by_id_async(
                        run_id=run.id,
                        conversation_id=lock_key,  # Use lock_key for lock release
                        # the agent loop: the security-flag merge takes
                        # it, and without it every background turn
                        # raises a TypeError in this finally
                        update=_merge_security_flags(
                            RunUpdate(
                                status=run_status,
                                metadata=_the_metadata_for_the_surface(run_type, run_update_metadata, the_failed_with),
                            ),
                            agent_loop,
                        ),
                        actor=actor,
                        lock_token=lock_token,
                    )
            elif settings.track_agent_run and run and run_status:
                # a failed update releases the lock: the turn never starts
                await _the_end_of_the_turn(
                    redis_client,
                    lock_key,
                    lock_token,
                    self.server.run_manager.update_run_by_id_async(
                        run_id=run.id,
                        conversation_id=lock_key,  # Use lock_key for lock release
                        update=_merge_security_flags(
                            RunUpdate(
                                status=run_status,
                                metadata=_the_metadata_for_the_surface(run_type, run_update_metadata, the_failed_with),
                            ),
                            agent_loop,
                        ),
                        actor=actor,
                        lock_token=lock_token,
                    ),
                )
            elif lock_key and lock_token and the_turn_failed:
                # The turn FAILED before the generator was returned, so
                # nothing else will release the lock.
                #
                # The release is NOT here for the ordinary path: the
                # turn itself is the lazy generator, and it runs later
                # while the response streams. Releasing the lock here
                # would release it BEFORE the turn runs, and a second
                # turn arriving during the streaming would be admitted.
                # The generator releases it instead, in its own finally.
                await _release_the_conversation_lock(redis_client, lock_key, lock_token)

    async def create_agent_stream_openai_chat_completions(
        self,
        agent_id: str,
        actor: User,
        request: LettaStreamingRequest,
        include_usage: bool = False,
        billing_context: "BillingContext | None" = None,
        attribution=None,
        principal_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        discarded_turn_counts: Optional[Dict[str, int]] = None,
    ) -> StreamingResponse:
        """
        Create OpenAI-compatible chat completions streaming response.

        Transforms Letta's internal streaming format to match OpenAI's
        ChatCompletionChunk schema, filtering out internal tool execution
        and only streaming assistant text responses.

        Args:
            agent_id: The agent ID to stream from
            actor: The user making the request
            request: The LettaStreamingRequest containing all request parameters

        Returns:
            StreamingResponse with OpenAI-formatted SSE chunks
        """
        # load the agent: it checks that it exists (a 404 if it does
        # not) and that this caller may have it
        await self.server.agent_manager.get_agent_by_id_async(agent_id, actor)

        # create standard Letta stream (returns SSE-formatted stream)
        #
        # The conversation goes with it: the surface's turns are on a
        # conversation, and the conversation is the lock's key - so a
        # second turn on the same conversation is refused with the busy
        # 409 rather than running beside the first.
        run, letta_stream_response = await self.create_agent_stream(
            agent_id=agent_id,
            actor=actor,
            request=request,
            run_type="openai_chat_completions",
            billing_context=billing_context,
            attribution=attribution,
            principal_id=principal_id,
            conversation_id=conversation_id,
            discarded_turn_counts=discarded_turn_counts,
        )

        # extract the stream iterator from the response
        if isinstance(letta_stream_response, StreamingResponseWithStatusCode):
            letta_stream = letta_stream_response.body_iterator
        else:
            raise LettaInvalidArgumentError(
                "Agent is not compatible with streaming mode",
                argument_name="model",
            )

        # create transformer with agent's model info
        completion_id = f"chatcmpl-{run.id if run else str(uuid4())}"

        transformer = OpenAIChatCompletionsStreamTransformer(
            # the chunk's model field is the REQUESTED AGENT ID, not
            # the LLM's name: the client asked for an agent, and the
            # agent is what it gets back
            model=agent_id,
            completion_id=completion_id,
            # the USAGE goes out only if the client asked for it: an
            # unasked chunk with empty choices breaks clients that
            # read choices[0]
            include_usage=include_usage,
        )

        # transform Letta SSE stream to OpenAI format (parser handles SSE strings)
        openai_stream = transformer.transform_stream(letta_stream)

        return _ClosingStreamingResponse(
            openai_stream,
            media_type="text/event-stream",
            the_turn=letta_stream,
        )

    async def create_agent_openai_chat_completion(
        self,
        agent_id: str,
        actor: User,
        request: LettaStreamingRequest,
        billing_context: "BillingContext | None" = None,
        conversation_id: Optional[str] = None,
        discarded_turn_counts: Optional[Dict[str, int]] = None,
        attribution=None,
        principal_id: Optional[str] = None,
    ) -> ChatCompletion:
        """The NON-STREAMING chat completion: one message, not a stream.

        It is the SAME turn as the streaming path: the same lock, the
        same caps, the same approval pre-check and the same run. The
        difference is only the answer's shape - one `choices[0].message`
        instead of a series of chunks.

        The stream is CONSUMED here, in full, and the assistant's text
        and the finish reason are read out of it. The generator is not
        closed early: its finally writes the run's terminal update and
        releases the lock, so the whole stream has to run.
        """
        await self.server.agent_manager.get_agent_by_id_async(agent_id, actor)

        run, letta_stream_response = await self.create_agent_stream(
            agent_id=agent_id,
            actor=actor,
            request=request,
            run_type="openai_chat_completions",
            billing_context=billing_context,
            attribution=attribution,
            principal_id=principal_id,
            conversation_id=conversation_id,
            discarded_turn_counts=discarded_turn_counts,
        )

        if isinstance(letta_stream_response, StreamingResponseWithStatusCode):
            letta_stream = letta_stream_response.body_iterator
        else:
            raise LettaInvalidArgumentError(
                "Agent is not compatible with streaming mode",
                argument_name="model",
            )

        completion_id = f"chatcmpl-{run.id if run else str(uuid4())}"

        transformer = OpenAIChatCompletionsStreamTransformer(
            # the chunk's model field is the REQUESTED AGENT ID, not
            # the LLM's name: the client asked for an agent, and the
            # agent is what it gets back
            model=agent_id,
            completion_id=completion_id,
            # this answer always carries the usage, in its own field
            include_usage=True,
        )

        # the assistant's text, the finish reason, the usage and the
        # error, read out of the transformed stream
        the_parts: List[str] = []
        the_finish_reason: Optional[str] = None
        the_error: Optional[Dict[str, str]] = None
        the_usage: Optional[Dict[str, int]] = None

        # The stream is read to its END, even after an error. The
        # native generator's finally writes the run's terminal update
        # and releases the lock, so stopping early strands both: the
        # run stays `running` and every later turn on that conversation
        # gets the busy 409.
        async for a_chunk in transformer.transform_stream(letta_stream):
            if not isinstance(a_chunk, str):
                continue
            the_payload = a_chunk[len("data: ") :].strip() if a_chunk.startswith("data: ") else a_chunk.strip()
            if the_payload == "[DONE]":
                continue
            try:
                the_parsed = json.loads(the_payload)
            except Exception:
                continue

            # the FIRST error is the one that is kept: the stream may
            # carry a generic one and then a specific one, and the
            # specific one is the answer.
            if the_parsed.get("error") and the_error is None:
                the_error = the_parsed["error"]

            # the usage, from the native stream's usage message: the
            # transformer carries it in the chunk's own field
            if the_parsed.get("usage"):
                the_usage = the_parsed["usage"]

            for a_choice in the_parsed.get("choices") or []:
                the_delta = a_choice.get("delta") or {}
                the_content = the_delta.get("content")
                if the_content:
                    the_parts.append(the_content)
                if a_choice.get("finish_reason"):
                    the_finish_reason = a_choice["finish_reason"]

        if the_error:
            # The turn failed: the answer is the ERROR, in the
            # surface's ONE error shape, and never a 200 with empty
            # content.
            #
            # The error's own message is the PROVIDER's, and it never
            # reaches the client: the shape's message is fixed.
            #
            # The status comes from the error's TYPE, through the same
            # table the stream uses, and every error after the turn
            # has started carries x-should-retry: false - a retry
            # would run the whole turn again, tool side effects
            # included.
            from letta.schemas.openai.chat_completion_response import the_surface_error_response

            # the error frame's field is `error_type` - and the
            # provider's own error carries a `type`: both are read, so
            # the type is the frame's own and not a default
            the_error_type = the_error.get("error_type") or the_error.get("type") or ""
            the_response = the_surface_error_response(
                _the_exception_for(the_error_type),
                the_status=_the_status_for(the_error_type),
                the_error_type=the_error_type,
            )
            the_response.headers["x-should-retry"] = "false"
            return the_response

        if the_finish_reason is None:
            # the stream ended without a final chunk: that is a
            # failure, and it fails CLOSED - never a 200 with an empty
            # message that reads as a completed completion.
            from letta.schemas.openai.chat_completion_response import the_surface_error_response

            the_response = the_surface_error_response(
                LLMError("the stream ended without a final chunk"),
                the_status=500,
            )
            the_response.headers["x-should-retry"] = "false"
            return the_response

        return ChatCompletion(
            id=completion_id,
            choices=[
                CompletionChoice(
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content="".join(the_parts),
                    ),
                    finish_reason=the_finish_reason,
                )
            ],
            created=int(datetime.now(timezone.utc).timestamp()),
            model=agent_id,
            object="chat.completion",
            usage=CompletionUsage(
                prompt_tokens=(the_usage or {}).get("prompt_tokens", 0),
                completion_tokens=(the_usage or {}).get("completion_tokens", 0),
                total_tokens=(the_usage or {}).get("total_tokens", 0),
            ),
        )

    def _create_error_aware_stream(
        self,
        agent_loop: BaseAgentV2,
        messages: list[MessageCreate],
        max_steps: int,
        stream_tokens: bool,
        run_id: Optional[str],
        use_assistant_message: bool,
        request_start_timestamp_ns: int,
        include_return_message_types: Optional[list[MessageType]],
        actor: User,
        provider_name: str,
        conversation_id: Optional[str] = None,
        lock_key: Optional[str] = None,
        # the holder's lock token: the terminal update releases the
        # lock with it
        lock_token: Optional[str] = None,
        lock_value: Optional[str] = None,
        redis_client=None,
        client_tools: Optional[list[ClientToolSchema]] = None,
        client_skills=None,
        override_system: str | None = None,
        include_compaction_messages: bool = False,
        billing_context: BillingContext | None = None,
        route_class: str = "foreground",
        is_background: bool = False,
        openai_responses_websocket: bool = False,
        run_type: str = "",
    ) -> AsyncIterator:
        """
        Create a stream with unified error handling.

        Returns:
            Async iterator that yields chunks with proper error handling
        """

        # the lock token and the client, captured for the generator's
        # terminal update and its release
        lock_release_token = lock_token
        lock_release_client = redis_client

        the_renewal: Optional[TheRenewal] = None

        async def error_aware_stream():
            """Stream that handles early LLM errors gracefully in streaming format."""
            nonlocal the_renewal
            run_status = None
            stop_reason = None
            error_data = None
            saw_done = False
            saw_error = False
            in_flight_attrs = {"route_class": route_class}
            in_flight_counter = (
                MetricRegistry().in_flight_background_counter if is_background else MetricRegistry().in_flight_foreground_counter
            )

            in_flight_counter.add(1, attributes=in_flight_attrs)
            from letta.monitoring.load_gate import get_load_gate

            _load_gate = get_load_gate()
            if is_background:
                _load_gate.on_bg_start()
            else:
                _load_gate.on_fg_start()

            async def _still_runs() -> bool:
                if not run_id or not self.runs_manager:
                    return True
                return (await self.runs_manager.get_run_by_id(run_id=run_id, actor=actor)).status in (RunStatus.created, RunStatus.running)

            def _on_loss() -> None:
                # the loop asks before each step and each tool
                agent_loop.has_lost_its_lock = True

            if lock_key and lock_value:
                the_renewal = TheRenewal(redis_client, lock_key, lock_value, _still_runs, _on_loss)

            try:
                stream = agent_loop.stream(
                    input_messages=messages,
                    max_steps=max_steps,
                    stream_tokens=stream_tokens,
                    run_id=run_id,
                    use_assistant_message=use_assistant_message,
                    request_start_timestamp_ns=request_start_timestamp_ns,
                    include_return_message_types=include_return_message_types,
                    conversation_id=conversation_id,
                    client_tools=client_tools,
                    client_skills=client_skills,
                    override_system=override_system,
                    include_compaction_messages=include_compaction_messages,
                    billing_context=billing_context,
                    openai_responses_websocket=openai_responses_websocket,
                )

                async for chunk in stream:
                    # Track terminal events (check at line start to avoid false positives in message content)
                    if isinstance(chunk, str):
                        if "\ndata: [DONE]" in chunk or chunk.startswith("data: [DONE]"):
                            saw_done = True
                        if "\nevent: error" in chunk or chunk.startswith("event: error"):
                            saw_error = True
                    yield chunk

                # Stream completed - check if we got a terminal event
                if not saw_done and not saw_error:
                    # Stream ended without terminal - treat as error to avoid hanging clients
                    logger.error(
                        f"Stream for run {run_id} ended without terminal event. "
                        f"Agent stop_reason: {agent_loop.stop_reason}. Emitting error + [DONE]."
                    )
                    stop_reason = LettaStopReason(stop_reason=StopReasonType.error)
                    error_message = LettaErrorMessage(
                        run_id=run_id,
                        error_type="stream_incomplete",
                        message="Stream ended unexpectedly without a terminal event.",
                        detail=None,
                    )
                    error_data = {"error": error_message.model_dump()}
                    yield f"data: {stop_reason.model_dump_json()}\n\n"
                    yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
                    yield "data: [DONE]\n\n"
                    saw_error = True
                    saw_done = True
                    run_status = RunStatus.failed

                else:
                    # The run's status follows what the stream said:
                    # a turn that ended with an ERROR FAILED, even
                    # though it ended - and a run recorded as
                    # `completed` reads as a turn that finished.
                    if agent_loop.stop_reason and agent_loop.stop_reason.stop_reason.value == "cancelled":
                        run_status = RunStatus.cancelled
                    elif saw_error or (
                        agent_loop.stop_reason
                        and agent_loop.stop_reason.stop_reason.run_status == RunStatus.failed
                    ):
                        run_status = RunStatus.failed
                    else:
                        run_status = RunStatus.completed
                    stop_reason = agent_loop.stop_reason if agent_loop.stop_reason else LettaStopReason(stop_reason=StopReasonType.end_turn)

            except LLMTimeoutError as e:
                MetricRegistry().request_timeout_counter.add(1, attributes=in_flight_attrs)
                MetricRegistry().provider_timeout_counter.add(1, attributes={"provider": provider_name})
                run_status = RunStatus.failed
                is_the_runs = is_the_runs_limit(e)
                stop_reason = LettaStopReason(stop_reason=StopReasonType.max_wall_clock_exceeded if is_the_runs else StopReasonType.llm_api_error)
                error_message = LettaErrorMessage(
                    run_id=run_id,
                    error_type="max_wall_clock_exceeded" if is_the_runs else "llm_timeout",
                    message="The LLM request timed out. Please try again.",
                    detail=the_sentence(e),
                )
                error_data = {"error": error_message.model_dump()}
                # The log carries the error TYPE, not the message: the
                # provider's message can carry the model's output.
                logger.error(f"Run {run_id} stopped with an LLM timeout error ({type(e).__name__})")
                yield f"data: {stop_reason.model_dump_json()}\n\n"
                yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
                # Send [DONE] marker to properly close the stream
                yield "data: [DONE]\n\n"
            except LLMRateLimitError as e:
                run_status = RunStatus.failed
                stop_reason = LettaStopReason(stop_reason=StopReasonType.llm_api_error)
                error_message = LettaErrorMessage(
                    run_id=run_id,
                    error_type="llm_rate_limit",
                    message="Rate limit exceeded for LLM model provider. Please wait before making another request.",
                    detail=the_sentence(e),
                )
                error_data = {"error": error_message.model_dump()}
                logger.warning(f"Run {run_id} stopped with an LLM rate limit error ({type(e).__name__})")
                yield f"data: {stop_reason.model_dump_json()}\n\n"
                yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
                # Send [DONE] marker to properly close the stream
                yield "data: [DONE]\n\n"
            except LLMAuthenticationError as e:
                run_status = RunStatus.failed
                stop_reason = LettaStopReason(stop_reason=StopReasonType.llm_api_error)
                error_message = LettaErrorMessage(
                    run_id=run_id,
                    error_type="llm_authentication",
                    message="Authentication failed with the LLM model provider.",
                    detail=the_sentence(e),
                )
                error_data = {"error": error_message.model_dump()}
                logger.warning(f"Run {run_id} stopped with an LLM authentication error ({type(e).__name__})")
                yield f"data: {stop_reason.model_dump_json()}\n\n"
                yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
                # Send [DONE] marker to properly close the stream
                yield "data: [DONE]\n\n"
            except LLMEmptyResponseError as e:
                run_status = RunStatus.failed
                stop_reason = LettaStopReason(stop_reason=StopReasonType.invalid_llm_response)
                error_message = LettaErrorMessage(
                    run_id=run_id,
                    error_type="llm_empty_response",
                    message="LLM returned an empty response.",
                    detail=the_sentence(e),
                )
                error_data = {"error": error_message.model_dump()}
                logger.warning(f"Run {run_id} stopped with an LLM empty response ({type(e).__name__})")
                yield f"data: {stop_reason.model_dump_json()}\n\n"
                yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
                # Send [DONE] marker to properly close the stream
                yield "data: [DONE]\n\n"
            except LLMError as e:
                run_status = RunStatus.failed
                stop_reason = LettaStopReason(stop_reason=StopReasonType.llm_api_error)
                error_message = LettaErrorMessage(
                    run_id=run_id,
                    error_type="llm_error",
                    message="An error occurred with the LLM request.",
                    detail=the_sentence(e),
                )
                error_data = {"error": error_message.model_dump()}
                logger.error(f"Run {run_id} stopped with an LLM error ({type(e).__name__})")
                yield f"data: {stop_reason.model_dump_json()}\n\n"
                yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
                # Send [DONE] marker to properly close the stream
                yield "data: [DONE]\n\n"
            except SystemPromptTokenExceededError as e:
                run_status = RunStatus.failed
                stop_reason = LettaStopReason(stop_reason=StopReasonType.context_window_overflow_in_system_prompt)
                error_detail = the_sentence(e)
                error_message = LettaErrorMessage(
                    run_id=run_id,
                    error_type=StopReasonType.context_window_overflow_in_system_prompt.value,
                    message=(
                        "Compaction failed because the system prompt is too large for this model's context window. "
                        "Reduce system instructions, memory blocks, or tools, or use a model with a larger context window."
                    ),
                    detail=error_detail,
                )
                error_data = {"error": error_message.model_dump()}
                # the log carries the error TYPE, not the detail: the
                # detail can carry the model's output
                logger.warning(f"Run {run_id} stopped with a system prompt overflow ({type(e).__name__})")
                yield f"data: {stop_reason.model_dump_json()}\n\n"
                yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
                # Send [DONE] marker to properly close the stream
                yield "data: [DONE]\n\n"
            except RunCancelledException:
                # Run was explicitly cancelled - this is not an error
                # The cancellation has already been handled by cancellation_aware_stream_wrapper
                logger.info(f"Run {run_id} was cancelled, exiting stream gracefully")
                # Mark as terminal BEFORE yielding [DONE]. Some consumers stop immediately
                # after receiving [DONE], so code after yield may never run.
                saw_done = True
                # Don't update run status in finally - cancellation is already recorded
                run_status = None  # Signal to finally block to skip update
                # Send [DONE] to properly close the stream
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                # CancelledError is a BaseException (Python 3.9+) that bypasses
                # `except Exception`. Caused by task cancellation or client disconnect.
                logger.warning(
                    f"Run {run_id} stream interrupted by asyncio.CancelledError "
                    f"(likely client disconnect or task cancellation). "
                    f"saw_done={saw_done}, saw_error={saw_error}, "
                    f"agent stop_reason={agent_loop.stop_reason}"
                )
                raise
            except Exception as e:
                run_status = RunStatus.failed
                stop_reason = LettaStopReason(stop_reason=StopReasonType.error)
                error_detail = the_sentence(e)
                error_message = LettaErrorMessage(
                    run_id=run_id,
                    error_type="internal_error",
                    message=error_detail if isinstance(e, LettaError) else "An unknown error occurred with the LLM streaming request.",
                    detail=error_detail,
                    error_code=(e.details or {}).get("error_code") if isinstance(e, LettaError) else None,
                )
                error_data = {"error": error_message.model_dump()}
                logger.error(f"Run {run_id} stopped with an unknown error ({type(e).__name__})")
                yield f"data: {stop_reason.model_dump_json()}\n\n"
                yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
                # Send [DONE] marker to properly close the stream
                yield "data: [DONE]\n\n"
                # Capture for Sentry but don't re-raise to allow stream to complete gracefully
                # the sentry capture leaves the MESSAGE out: it can
                # carry the model's output, and a reporting sink is a
                # place content reaches
                capture_sentry_exception(e, include_message=False)
            finally:
                # If run_status was never set and the stream ended without [DONE],
                # mark as failed so the run doesn't stay "running" forever.
                # For background runs, the background stream processor handles
                # terminal state updates (and has better error context), so we
                # only log here to avoid overwriting the correct stop_reason.
                if run_id and self.runs_manager and run_status is None and not saw_done:
                    if is_background:
                        logger.warning(
                            f"Run {run_id} stream ended without setting run_status or emitting [DONE]. "
                            f"Skipping run update — background stream processor will handle terminal state."
                        )
                    else:
                        logger.warning(f"Run {run_id} stream ended without setting run_status or emitting [DONE]. Marking as failed.")
                        run_status = RunStatus.failed
                        stop_reason = LettaStopReason(stop_reason=StopReasonType.error)
                        error_data = {
                            "error": {
                                "run_id": run_id,
                                "error_type": "stream_incomplete",
                                "message": "Stream ended unexpectedly without a terminal event.",
                            }
                        }

                # The counters come FIRST: they are not awaits, so
                # they run even when the scope below is cancelled.
                in_flight_counter.add(-1, attributes=in_flight_attrs)
                if is_background:
                    _load_gate.on_bg_end()
                else:
                    _load_gate.on_fg_end()

                # always update run status, whether success or failure
                # NOTE (v0.16.33): this finally runs AFTER GeneratorExit (client
                # disconnect may have fired) — the flags list is COMPLETE at this
                # point (detection fires during streaming, never after). Do not
                # move finalization before stream completion.
                if run_id and self.runs_manager and run_status:
                    # Extract stop_reason enum value from LettaStopReason object
                    stop_reason_value = stop_reason.stop_reason if stop_reason else StopReasonType.error.value
                    # shielded: a client that leaves cancels this scope, and
                    # the run would stay `running` with the conversation locked
                    await _shielded(
                        _the_end_of_the_turn(
                            lock_release_client,
                            lock_key,
                            lock_release_token,
                            self.runs_manager.update_run_by_id_async(
                                run_id=run_id,
                                conversation_id=lock_key,  # Use lock_key for lock release
                                update=_merge_security_flags(
                                    RunUpdate(
                                        status=run_status,
                                        stop_reason=stop_reason_value,
                                        metadata=_the_metadata_for_the_surface(run_type, error_data, None),
                                    ),
                                    agent_loop,
                                ),
                                actor=actor,
                                # the holder's token: without it the release
                                # would be skipped, and the lock would sit
                                # until it expired
                                lock_token=lock_release_token,
                            ),
                            the_renewal,
                        )
                    )
                if not (run_id and run_status):
                    # No run update will release the lock: either the
                    # runs are not tracked, or the run was never
                    # created, or it has no status.
                    #
                    # The lock is released HERE - in the generator's own
                    # finally - because the turn is the lazy
                    # generator: it runs while the response streams,
                    # and a release before that would let a second turn
                    # in beside the first.
                    #
                    # The condition is not (run_id and run_status):
                    # a run that EXISTS but has no status DOES take
                    # this path. That is safe at the END of the turn:
                    # the turn is over, so no terminal update is
                    # coming, and the lock must not be left for its
                    # TTL. A run with a status is released by its own
                    # terminal update instead.
                    #
                    # The release is SHIELDED: a client that
                    # disconnects cancels this scope, and a cancelled
                    # await of the release would leave the lock for
                    # its whole TTL - about sixteen minutes of busy
                    # 409s for the caller's own conversation.
                    await _shielded(_the_end_without_a_status())

        async def _the_end_without_a_status() -> None:
            """The lock's release, and the security flags a cancelled turn
            collected: its status is already recorded, its flags are not."""
            if the_renewal is not None:
                await the_renewal.ends()
            if lock_key and lock_release_token:
                await _release_the_conversation_lock(lock_release_client, lock_key, lock_release_token)
            if run_id and self.runs_manager and getattr(agent_loop, "_security_flags", None):
                await self.runs_manager.update_run_by_id_async(
                    run_id=run_id, update=_merge_security_flags(RunUpdate(), agent_loop), actor=actor
                )

        return error_aware_stream()

    def _is_token_streaming_compatible(self, agent: AgentState, is_answered_whole: bool = False) -> bool:
        """Check if agent's model supports token-level streaming."""
        base_compatible = agent.llm_config.model_endpoint_type in [
            "anthropic",
            "openai",
            "bedrock",
            "deepseek",
            "zai",
            "zai_coding",
            "chatgpt_oauth",
            "minimax",
            "openrouter",
        ]
        google_letta_v1 = agent.agent_type == AgentType.letta_v1_agent and agent.llm_config.model_endpoint_type in [
            "google_ai",
            "google_vertex",
        ]
        # The older types have no filter for words. Without a reader, vLLM writes the whole answer.
        vllm_letta_v1 = (
            agent.agent_type == AgentType.letta_v1_agent
            and agent.llm_config.model_endpoint_type == "vllm"
            and model_settings.vllm_word_streaming
            and not is_answered_whole
        )
        return base_compatible or google_letta_v1 or vllm_letta_v1

    @staticmethod
    def _map_sse_error_type_to_disconnect_reason(error_type: Optional[str]) -> str:
        """Map stream error types to SSE disconnect reason taxonomy."""
        if error_type == "llm_timeout":
            return "timeout"
        if error_type in {
            "llm_error",
            "llm_rate_limit",
            "llm_authentication",
            "llm_empty_response",
            "internal_error",
            "stream_incomplete",
            StopReasonType.context_window_overflow_in_system_prompt.value,
        }:
            return "upstream_error"
        return "unknown"

    @staticmethod
    def _extract_sse_error_type(chunk: str) -> Optional[str]:
        """Extract Letta stream error_type from an SSE error chunk."""
        if not ("\nevent: error" in chunk or chunk.startswith("event: error")):
            return None

        for line in chunk.splitlines():
            if not line.startswith("data: "):
                continue
            try:
                payload = json.loads(line[len("data: ") :])
            except json.JSONDecodeError:
                continue

            if isinstance(payload, dict):
                error_type = payload.get("error_type")
                if isinstance(error_type, str):
                    return error_type
        return None

    def _create_sse_lifecycle_stream(self, stream_generator: AsyncIterator, route_class: str) -> AsyncIterator:
        """Wrap a stream generator with SSE lifecycle metrics instrumentation."""

        async def instrumented_stream():
            start_ns = get_utc_timestamp_ns()
            attrs = {"route_class": route_class}
            saw_done = False
            saw_error = False
            error_type = None
            disconnect_reason = None

            MetricRegistry().sse_active_sessions_counter.add(1, attributes=attrs)

            try:
                async for chunk in stream_generator:
                    if isinstance(chunk, str):
                        if "\ndata: [DONE]" in chunk or chunk.startswith("data: [DONE]"):
                            saw_done = True
                        if "\nevent: error" in chunk or chunk.startswith("event: error"):
                            saw_error = True
                            parsed_error_type = self._extract_sse_error_type(chunk)
                            if parsed_error_type:
                                error_type = parsed_error_type

                    yield chunk
            except asyncio.CancelledError:
                disconnect_reason = "client_cancel"
                raise
            except (BrokenPipeError, ConnectionError, ConnectionResetError):
                disconnect_reason = "network_error"
                raise
            except TimeoutError:
                disconnect_reason = "timeout"
                raise
            finally:
                await close_stream(stream_generator)
                MetricRegistry().sse_active_sessions_counter.add(-1, attributes=attrs)

                duration_ms = (get_utc_timestamp_ns() - start_ns) / 1_000_000
                MetricRegistry().sse_duration_ms_histogram.record(duration_ms, attributes=attrs)

                if disconnect_reason is None and saw_error:
                    disconnect_reason = self._map_sse_error_type_to_disconnect_reason(error_type)
                if disconnect_reason is None and not saw_done:
                    disconnect_reason = "unknown"

                if disconnect_reason:
                    MetricRegistry().sse_disconnect_counter.add(
                        1,
                        attributes={"reason": disconnect_reason, "route_class": route_class},
                    )

        return instrumented_stream()

    async def _create_run(
        self,
        agent_id: str,
        request: LettaStreamingRequest,
        run_type: str,
        actor: User,
        conversation_id: Optional[str] = None,
        principal_id: Optional[str] = None,
        lock_token: Optional[str] = None,
        discarded_turn_counts: Optional[Dict[str, int]] = None,
    ) -> PydanticRun:
        """Create a run for tracking execution.

        The run carries the request's principal, exactly as the native
        non-streaming path does: without it, resumed work builds
        NO_API_PRINCIPAL and the revoked-app checks are skipped on
        resume.

        The run also carries the DISCARDED turn counts - how many
        turns of each role the client sent and the server dropped.
        Counts only: a discarded turn's content is never recorded.
        """
        the_counts = dict(discarded_turn_counts or {})
        run = await self.runs_manager.create_run(
            pydantic_run=PydanticRun(
                agent_id=agent_id,
                conversation_id=conversation_id,
                background=request.background or False,
                metadata={
                    "run_type": run_type,
                    # the conversation lock's token: the terminal
                    # update releases the lock ONLY if this run still
                    # holds it (a lock that expired under a long run, or
                    # that another run took over, must not be deleted by
                    # this run on its way out)
                    **({"lock_token": lock_token} if lock_token else {}),
                    # the discarded turns, as COUNTS: a discarded
                    # turn's content is never recorded
                    **({"discarded_turn_counts": the_counts} if the_counts else {}),
                },
                request_config=LettaRequestConfig.from_letta_request(request),
                principal_id=principal_id,
            ),
            actor=actor,
        )
        return run

    async def _update_run_status(
        self,
        run_id: str,
        status: RunStatus,
        actor: User,
        error: Optional[str] = None,
        stop_reason: Optional[str] = None,
        conversation_id: Optional[str] = None,
        agent_loop=None,  # v0.16.33: for _merge_security_flags (helper currently has zero callers — the merge is inert-until-wired)
    ):
        """Update the status of a run."""
        if not self.runs_manager:
            return

        update = _merge_security_flags(RunUpdate(status=status), agent_loop) if agent_loop else RunUpdate(status=status)
        if error:
            update.metadata = {"error": error}
        if stop_reason:
            update.stop_reason = stop_reason

        await self.runs_manager.update_run_by_id_async(
            run_id=run_id,
            update=update,
            actor=actor,
            conversation_id=conversation_id,
        )


# The OpenAI shape's finish_reason values the surface emits: "stop"
# and "length", and only those. "tool_calls" and "content_filter" are
# never emitted - the surface's agent calls its own tools, and there is
# no content filter here.
_THE_FINISH_REASONS = ("stop", "length")


# The stop-reason table: EVERY member of StopReasonType, and what the
# surface does for it. There is no default: a member that is not in
# this table fails closed, to an error event, and never to "stop".
#
# The keys are checked against the enum by a test, so a new member
# fails until it is mapped.
#
# The values are:
#   ("stop", None)     - a 200, with this finish_reason
#   ("length", None)   - a 200, with this finish_reason
#   ("error", message) - an error event, with this fixed message
_THE_STOP_REASON_TABLE: dict[StopReasonType, tuple[Optional[str], Optional[str]]] = {
    # the turn ended normally
    StopReasonType.end_turn: ("stop", None),
    StopReasonType.tool_rule: ("stop", None),
    # the turn ran out of steps
    StopReasonType.max_steps: ("length", None),
    # the turn needs a human to answer an approval
    StopReasonType.requires_approval: ("error", "the run is waiting for an approval"),
    # the turn could not pay for itself
    StopReasonType.insufficient_credits: ("error", "the run ran out of credits"),
    # the turn was cancelled
    StopReasonType.cancelled: ("error", "the run was cancelled"),
    # every failed stop is an error, and never a 200 with empty content
    StopReasonType.error: ("error", "the run ended in an error"),
    StopReasonType.llm_api_error: ("error", "the run ended in an error"),
    StopReasonType.invalid_llm_response: ("error", "the run ended in an error"),
    StopReasonType.invalid_tool_call: ("error", "the run ended in an error"),
    StopReasonType.no_tool_call: ("error", "the run ended in an error"),
    # The run's OWN token budget ran out: that is an error. The MODEL's
    # answer being cut is a different thing, and it is handled by the
    # caller of this table, which knows whether the model's output was
    # truncated (see LettaStopReason.model_output_truncated).
    StopReasonType.max_tokens_exceeded: ("error", "the run ended in an error"),
    StopReasonType.max_wall_clock_exceeded: ("error", "the run ended in an error"),
    StopReasonType.context_window_overflow_in_system_prompt: ("error", "the run ended in an error"),
}


# The FIXED message for each error type the native stream emits. The
# native frame carries the provider's own message and detail; these
# are what the client gets instead.
_THE_FIXED_ERROR_MESSAGES = {
    "llm_timeout": "The LLM request timed out. Please try again.",
    "llm_rate_limit": "Rate limit exceeded for LLM model provider. Please wait before making another request.",
    "llm_authentication": "Authentication failed with the LLM model provider.",
    "llm_empty_response": "LLM returned an empty response.",
    "llm_error": "An error occurred with the LLM request.",
    "stream_incomplete": "The stream ended unexpectedly.",
}


# The status each error TYPE gets, on the surface. The tree's own
# handlers are the truth: a rate limit is a 429, a timeout is a 504, a
# bad request is a 400, and so on.
_THE_ERROR_TYPE_STATUSES = {
    "llm_rate_limit": 429,
    "llm_timeout": 504,
    # the provider refused the SERVER's key: that is an upstream
    # failure, and a 401 would tell the caller that its OWN key is
    # wrong
    "llm_authentication": 502,
    "llm_bad_request": 400,
    "llm_empty_response": 500,
    "llm_error": 500,
    "stream_incomplete": 500,
    # the stop reasons that are errors
    "error": 500,
    "llm_api_error": 500,
    "invalid_llm_response": 500,
    "invalid_tool_call": 500,
    "no_tool_call": 500,
    "max_tokens_exceeded": 500,
    "max_wall_clock_exceeded": 500,
    "context_window_overflow_in_system_prompt": 400,
    "cancelled": 409,
    "insufficient_credits": 402,
    "requires_approval": 409,
}


def _the_status_for(error_type: str) -> int:
    """The status for an error TYPE the surface built itself.

    An error type that is not in the table is a 500: the service
    failed in a way nobody planned for, and a client that retries it
    must be told so.
    """
    return _THE_ERROR_TYPE_STATUSES.get(error_type, 500)


def _the_exception_for(error_type: str) -> Exception:
    """The exception that carries an error TYPE's status.

    The status is the point; the exception is only how the shape is
    built. Its own text never reaches the client.
    """
    from letta.errors import (
        LLMAuthenticationError,
        LLMBadRequestError,
        LLMInsufficientCreditsError,
        LLMRateLimitError,
        LLMTimeoutError,
    )

    the_status = _the_status_for(error_type)
    if the_status == 429:
        return LLMRateLimitError("the model provider's rate limit")
    if the_status == 504:
        return LLMTimeoutError("the model provider did not answer in time")
    if the_status == 502:
        return LLMAuthenticationError("the model provider refused the credential")
    if the_status == 400:
        return LLMBadRequestError("the model provider refused the request")
    if the_status == 402:
        return LLMInsufficientCreditsError("the run ran out of credits")
    return LLMError("the run ended in an error")


def _the_error_for_the_run(run_type: str, the_error: Exception) -> str:
    """What the run's metadata says about a failed turn.

    The exception's own text is the PROVIDER's or the CLIENT's, and on
    a surface run it never lands in the row: the metadata carries the
    exception's TYPE, and not its message. The native routes keep the
    message, because their operators read the run's row: in our own
    words, without the text of the model server.
    """
    if run_type == "openai_chat_completions":
        return type(the_error).__name__
    return the_sentence(the_error)


def _the_metadata_for_the_surface(
    run_type: str,
    the_metadata: Optional[Dict[str, Any]],
    the_error: Optional[BaseException],
) -> Optional[Dict[str, Any]]:
    """The run's metadata, reduced for a surface run.

    The generator's own branches write the exception's TEXT into the
    metadata, and the text is the provider's or the client's. So just
    before the run's final update the metadata is reduced: the run's
    id, and the error's TYPE - and never the text.

    The native routes keep the text, because their operators read the
    run's row.
    """
    if run_type != "openai_chat_completions":
        return the_metadata
    if the_metadata is None:
        return None

    the_reduced = {}
    for a_key, a_value in the_metadata.items():
        if a_key == "error":
            # the error's TYPE, and not its text
            if isinstance(a_value, dict):
                # the generator's own error frame: the run's id and the
                # error's type, and never the message or the detail
                the_reduced[a_key] = {k: a_value.get(k) for k in ("run_id", "error_type")}
            else:
                the_reduced[a_key] = type(the_error).__name__ if the_error is not None else "error"
            continue
        the_reduced[a_key] = a_value
    return the_reduced


def _the_stop_reason_value(stop_reason_type) -> str:
    """The stop reason's VALUE, and not the class name.

    `str(StopReasonType.llm_api_error)` is "StopReasonType.llm_api_error"
    - an internal class name, and the client parses the error's type.
    """
    the_value = getattr(stop_reason_type, "value", None)
    if isinstance(the_value, str):
        return the_value
    return str(stop_reason_type)


def _the_fixed_error_message(error_type: str) -> str:
    """The FIXED message for an error type.

    An error type that is not in the table gets a FIXED generic
    message: the provider's own text never reaches the client.
    """
    return _THE_FIXED_ERROR_MESSAGES.get(error_type, "An error occurred with the LLM request.")


def _the_finish_reason(stop_reason_type: StopReasonType) -> tuple[Optional[str], Optional[str]]:
    """The surface's answer for a stop reason: the finish_reason and
    the error message.

    An unmapped member FAILS CLOSED: it is an error with a fixed
    message, and never "stop".
    """
    the_mapped = _THE_STOP_REASON_TABLE.get(stop_reason_type)
    if the_mapped is None:
        return ("error", "the run ended in an error")
    return the_mapped


class OpenAIChatCompletionsStreamTransformer:
    """
    Transforms Letta streaming messages into OpenAI ChatCompletionChunk format.
    Filters out internal tool execution and only streams assistant text responses.
    """

    def __init__(self, model: str, completion_id: str, include_usage: bool = False):
        """
        Initialize the transformer.

        Args:
            model: Model name to include in chunks
            completion_id: Unique ID for this completion (format: chatcmpl-{uuid})
        """
        self.model = model
        self.completion_id = completion_id
        self.first_chunk = True
        self.created = int(time.time())
        # the finish_reason the final chunk carries: it comes from the
        # stop reason, through the table. "stop" is the default ONLY
        # for a stream that ended without one - a mapped stop reason
        # always replaces it.
        # the finish reason starts at NONE: a stream that ends without
        # a stop reason has not finished, and "stop" would read as a
        # completed completion
        self._the_finish_reason: Optional[str] = None
        # whether an error frame came: then no final chunk follows
        self._the_saw_an_error = False
        # the generic error frame, held until a stop reason says
        # whether a more specific error follows it
        self._the_pending_error = None
        # the failed stop reason: its value and the fixed message
        self._the_failed_stop: Optional[tuple] = None
        # the stream carried a stop reason at all
        self._the_saw_a_stop_reason = False
        # the transformer itself failed
        self._the_transformer_failed = False
        # the client asked for the usage
        self._the_include_usage = include_usage
        # the native stream's token counts, when it reported them
        self._the_usage: Optional[Dict[str, int]] = None

    def _the_usage_chunk(self) -> "ChatCompletionChunk | None":
        """The chunk that carries the usage, when there is one.

        The usage is the native stream's token counts. A client that
        reads them reads them from the chunk's own field, and not
        from a chunk of its own.
        """
        if not self._the_usage:
            return None
        return ChatCompletionChunk(
            id=self.completion_id,
            object="chat.completion.chunk",
            created=self.created,
            model=self.model,
            choices=[],
            usage=CompletionUsage(
                prompt_tokens=self._the_usage["prompt_tokens"],
                completion_tokens=self._the_usage["completion_tokens"],
                total_tokens=self._the_usage["total_tokens"],
            ),
        )

    def _the_ending(self) -> List[str]:
        """The ENDING of the stream: exactly one ending, and the DONE.

        The ending is chosen in this order:
        1. the transformer itself failed: `server_error`;
        2. the error frame's type is one the fixed messages name:
           that type - only the frame knows a rate limit, a timeout
           or a bad key, and the stop reason says only that the turn
           failed;
        3. a failed stop reason: its value;
        4. any other error frame: `error`;
        5. no stop reason at all: `stream_incomplete`;
        6. otherwise the final chunk, and then the usage chunk - and
           the usage chunk ONLY if the client asked for it.

        The ending goes out AFTER the native stream ends, because the
        native generator's finally - which writes the run's terminal
        update and releases the lock - runs then. A client that sees
        the ending first closes the connection, and the generator's
        finally never gets to run.
        """
        if self._the_transformer_failed:
            return [self._the_error_chunk_text("server_error", "the stream could not be transformed")]

        if self._the_pending_error is not None:
            the_type = getattr(self._the_pending_error, "error_type", "") or ""
            if the_type in _THE_FIXED_ERROR_MESSAGES:
                # the frame knows a rate limit, a timeout or a bad
                # key, and the stop reason does not: it says only
                # that the turn failed
                return [self._the_error_chunk_text(the_type, _the_fixed_error_message(the_type))]

        if self._the_failed_stop is not None:
            the_stop_reason, the_message = self._the_failed_stop
            return [self._the_error_chunk_text(_the_stop_reason_value(the_stop_reason), the_message)]

        if self._the_pending_error is not None:
            return [self._the_error_chunk_text("error", _the_fixed_error_message("llm_error"))]

        if not self._the_saw_a_stop_reason:
            # no stop reason at all: the stream ended without saying
            # how, and that is a failure - never a silent success
            return [self._the_error_chunk_text("stream_incomplete", _the_fixed_error_message("stream_incomplete"))]

        the_ending = [
            ChatCompletionChunk(
                id=self.completion_id,
                object="chat.completion.chunk",
                created=self.created,
                model=self.model,
                choices=[
                    Choice(
                        index=0,
                        delta=ChoiceDelta(),
                        finish_reason=self._the_finish_reason,
                    )
                ],
            ).model_dump_json()
        ]

        # the USAGE goes out with the final chunk, in the chunk's own
        # field - and ONLY if the client asked for it: an unasked
        # chunk with empty choices breaks clients that read
        # choices[0].
        if self._the_include_usage and self._the_usage:
            the_ending.append(self._the_usage_chunk().model_dump_json())

        return the_ending

    def _the_error_chunk_text(self, the_type: str, the_message: str) -> str:
        """The error event, as the JSON the client reads."""
        return json.dumps(
            {
                "id": self.completion_id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [],
                "error": {"message": the_message, "type": the_type},
            }
        )

    def _the_error_chunk(self, the_error: LettaErrorMessage) -> ChatCompletionChunk:
        """The OpenAI error chunk for a native error frame.

        The message is FIXED by the error's type: the native frame's
        own message and detail are the provider's, and they never
        reach the client.

        It carries NO finish reason: an error is not a finished
        completion, so a client that reads the finish reason does not
        see a "stop".
        """
        return ChatCompletionChunk(
            id=self.completion_id,
            object="chat.completion.chunk",
            created=self.created,
            model=self.model,
            choices=[],
            error={"message": _the_fixed_error_message(the_error.error_type), "type": the_error.error_type},
        )

    def _the_error_event(self, stop_reason_type, the_message: str) -> ChatCompletionChunk:
        """The OpenAI error chunk for a failed stop.

        The message is FIXED by the table, and it carries NO finish
        reason: a failed stop is not a finished completion.
        """
        return ChatCompletionChunk(
            id=self.completion_id,
            object="chat.completion.chunk",
            created=self.created,
            model=self.model,
            choices=[],
            # the type is the stop reason's VALUE ("llm_api_error"),
            # and not the class name ("StopReasonType.llm_api_error"):
            # the client parses it, and the class name means nothing
            # outside this tree.
            error={"message": the_message, "type": _the_stop_reason_value(stop_reason_type)},
        )

    # TODO: This is lowkey really ugly and poor code design, but this works fine for now
    def _parse_sse_chunk(self, sse_string: str):
        """
        Parse SSE-formatted string back into a message object.

        Args:
            sse_string: SSE formatted string like "data: {...}\n\n"

        Returns:
            Parsed message object or None if can't parse
        """
        try:
            # the ERROR frame: the native stream's error, which the
            # surface turns into an OpenAI error event. The native
            # message and detail are the PROVIDER's, and they never
            # reach the client.
            if sse_string.startswith("event: error"):
                the_payload = sse_string[len("event: error") :].strip()
                if the_payload.startswith("data: "):
                    the_payload = the_payload[len("data: ") :].strip()
                if the_payload:
                    the_data = json.loads(the_payload)
                    the_error = the_data.get("error", the_data)
                    # the run id is not always in the frame, and the
                    # error chunk does not need it
                    the_error.setdefault("run_id", "")
                    return LettaErrorMessage(**the_error)
                raise ValueError("an error frame with no data")

            # strip SSE formatting
            if sse_string.startswith("data: "):
                json_str = sse_string[6:].strip()

                # handle [DONE] marker
                if json_str == "[DONE]":
                    return MessageStreamStatus.done

                # parse JSON
                data = json.loads(json_str)

                # reconstruct message object based on message_type
                message_type = data.get("message_type")

                if message_type == "assistant_message":
                    return AssistantMessage(**data)
                elif message_type == "usage_statistics":
                    return LettaUsageStatistics(**data)
                elif message_type == "stop_reason":
                    # the stop reason is KEPT: the final chunk's
                    # finish_reason comes from it, and the table
                    # decides what the surface does for it
                    return LettaStopReason(**data)
                else:
                    # other message types we skip
                    return None
            return None
        except Exception as e:
            logger.warning(f"Failed to parse an SSE chunk ({type(e).__name__})")
            # A frame that cannot be read is an error, and never a good
            # ending: it may have been the error, or part of the answer.
            return LettaErrorMessage(run_id="", error_type="error", message="", detail=None)

    async def transform_stream(self, letta_stream: AsyncIterator) -> AsyncIterator[str]:
        """
        Transform Letta stream to OpenAI ChatCompletionChunk SSE format.

        Args:
            letta_stream: Async iterator of Letta messages (may be SSE strings or objects)

        Yields:
            SSE-formatted strings: "data: {json}\n\n"
        """
        try:
            async for raw_chunk in letta_stream:
                # parse SSE string if needed
                if isinstance(raw_chunk, str):
                    chunk = self._parse_sse_chunk(raw_chunk)
                    if chunk is None:
                        continue  # skip unparseable or filtered chunks
                else:
                    chunk = raw_chunk

                # only process assistant messages
                if isinstance(chunk, AssistantMessage):
                    if self._the_transformer_failed:
                        continue
                    try:
                        the_texts = [a_text async for a_text in self._process_assistant_message(chunk)]
                    except Exception as e:
                        # keep READING: the native generator must run to its end
                        logger.error(f"Error in the OpenAI stream transformation ({type(e).__name__})")
                        self._the_transformer_failed = True
                        continue
                    for a_text in the_texts:
                        yield a_text

                # the ERROR frame: an OpenAI error event with a FIXED
                # message for the error's type. The native message and
                # detail are the provider's, and they never reach the
                # client. No stop chunk follows.
                elif isinstance(chunk, LettaUsageStatistics):
                    # the USAGE: the native stream's token counts.
                    # The OpenAI chunk carries them in its own field,
                    # and a client reads them from there.
                    self._the_usage = {
                        "prompt_tokens": chunk.prompt_tokens,
                        "completion_tokens": chunk.completion_tokens,
                        "total_tokens": chunk.total_tokens,
                    }

                elif isinstance(chunk, LettaErrorMessage):
                    # the native stream carries BOTH an error frame
                    # and a stop reason, and the client must get ONE
                    # error event - the specific one, which carries
                    # the stop reason's value as its type.
                    #
                    # So the generic error frame is HELD: it is sent
                    # when the stream ends, unless a stop reason has
                    # already sent the specific one.
                    if self._the_pending_error is None:
                        self._the_pending_error = chunk
                    self._the_saw_an_error = True

                # the STOP REASON: it decides the final chunk's
                # finish_reason, through the table
                elif isinstance(chunk, LettaStopReason):
                    self._the_saw_a_stop_reason = True
                    the_finish_reason, the_error_message = _the_finish_reason(chunk.stop_reason)
                    if the_error_message is not None and getattr(chunk, "model_output_truncated", False):
                        # The MODEL's own answer was cut short: this is
                        # not a failure of the run. The text that came is
                        # the answer, and the finish_reason says it was
                        # cut - as OpenAI's own API does.
                        the_finish_reason = "length"
                        the_error_message = None
                    if the_error_message is not None:
                        # a failed stop is an ERROR event, never a 200
                        # with empty content.
                        #
                        # It is the SPECIFIC error, and it is RECORDED
                        # here and SENT at the END of the stream: the
                        # client closes the connection as soon as it
                        # sees an event, and the native generator's
                        # finally - which writes the run's terminal
                        # update and releases the lock - has not run
                        # yet when the event goes out.
                        self._the_failed_stop = (chunk.stop_reason, the_error_message)
                        self._the_pending_error = None
                        self._the_saw_an_error = True
                    else:
                        self._the_finish_reason = the_finish_reason

                # handle completion status
                # handle completion status: the native stream is
                # DONE, but the ENDING goes out AFTER the loop - so
                # the native generator's finally has run, and the
                # run's terminal update is written and the lock is
                # released before the client sees the end.
                elif chunk == MessageStreamStatus.done:
                    continue

            # The ENDING. It goes out after the loop, and it is
            # exactly ONE ending, chosen in this order:
            #   1. the transformer itself failed: server_error;
            #   2. the error frame's type is one the fixed messages
            #      name: that type (only the frame knows a rate
            #      limit, a timeout or a bad key);
            #   3. a failed stop reason: its value;
            #   4. any other error frame: error;
            #   5. no stop reason at all: stream_incomplete;
            #   6. otherwise the final chunk, and then the usage
            #      chunk - and the usage chunk ONLY if the client
            #      asked for it, because an unasked chunk with empty
            #      choices breaks clients that read choices[0].
            the_ending = self._the_ending()
            for a_chunk in the_ending:
                yield f"data: {a_chunk}\n\n"

            yield "data: [DONE]\n\n"

        except Exception as e:
            # the log carries the error TYPE, not the message; and the
            # chunk the client gets carries a FIXED message, not the
            # exception's own text
            logger.error(f"Error in the OpenAI stream transformation ({type(e).__name__})")
            self._the_transformer_failed = True
            error_chunk = {"error": {"message": "the stream could not be transformed", "type": "server_error"}}
            yield f"data: {json.dumps(error_chunk)}\n\n"
            yield "data: [DONE]\n\n"

    async def _process_assistant_message(self, message: AssistantMessage) -> AsyncIterator[str]:
        """
        Convert AssistantMessage to OpenAI ChatCompletionChunk(s).

        Args:
            message: Letta AssistantMessage with content

        Yields:
            SSE-formatted chunk strings
        """
        # extract text from content (can be string or list of TextContent)
        text_content = self._extract_text_content(message.content)
        if not text_content:
            return

        # emit role on first chunk only
        if self.first_chunk:
            self.first_chunk = False
            # first chunk includes role
            chunk = ChatCompletionChunk(
                id=self.completion_id,
                object="chat.completion.chunk",
                created=self.created,
                model=self.model,
                choices=[
                    Choice(
                        index=0,
                        delta=ChoiceDelta(role="assistant", content=text_content),
                        finish_reason=None,
                    )
                ],
            )
        else:
            # subsequent chunks just have content
            chunk = ChatCompletionChunk(
                id=self.completion_id,
                object="chat.completion.chunk",
                created=self.created,
                model=self.model,
                choices=[
                    Choice(
                        index=0,
                        delta=ChoiceDelta(content=text_content),
                        finish_reason=None,
                    )
                ],
            )

        yield f"data: {chunk.model_dump_json()}\n\n"

    def _extract_text_content(self, content: Union[str, list[TextContent]]) -> str:
        """
        Extract text string from content field.

        Args:
            content: Either a string or list of TextContent objects

        Returns:
            Extracted text string
        """
        if isinstance(content, str):
            return content
        elif isinstance(content, list):
            # concatenate all TextContent items
            text_parts = []
            for item in content:
                if isinstance(item, TextContent):
                    text_parts.append(item.text)
            return "".join(text_parts)
        return ""
