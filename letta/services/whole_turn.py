"""A turn whose answer isn't streamed: the lock of its conversation, its run, the agent's loop, and the end of all three.

The streams have the same in letta/services/streaming_service.py.
"""

from typing import Optional
from uuid import uuid4

from letta.agents.agent_loop import AgentLoop
from letta.constants import REDIS_RUN_ID_PREFIX
from letta.data_sources.redis_client import get_redis_client, the_lock_value
from letta.errors import ConversationBusyError
from letta.schemas.enums import RunStatus
from letta.schemas.job import LettaRequestConfig
from letta.schemas.letta_response import LettaResponse
from letta.schemas.run import Run
from letta.services.error_words import the_sentence
from letta.services.lock_renewal import TheRenewal, as_the_agent_is_now, take_the_lock
from letta.services.streaming_service import derive_request_token, enrich_conversation_busy_error
from letta.settings import settings


class TheOnlyTurn:
    """The lock of a conversation, from before its run exists until after its end.

    Two turns at a time would store their messages over each other. The key is the conversation, or
    the agent for the agent's own messages, which are its default conversation as well.
    """

    def __init__(self, redis_client, lock_key: str, request_token: str):
        self._redis_client, self._lock_key, self._request_token = redis_client, lock_key, request_token
        self.token = str(uuid4())
        self._renewal = None

    @classmethod
    async def take(cls, lock_key: str, messages, actor, principal_id: Optional[str]) -> "TheOnlyTurn":
        """Raises ConversationBusyError if there's another one. Then there's no run and no message yet."""
        redis_client = await get_redis_client()
        # the ids that the caller gave to its messages: they recognize a request that is sent again
        a_turn = cls(redis_client, lock_key, derive_request_token([a_message.otid for a_message in messages if a_message.otid]))
        try:
            await take_the_lock(redis_client, messages, actor, conversation_id=lock_key, token=a_turn.token, otid_hash=a_turn._request_token)
        except ConversationBusyError as e:
            raise await enrich_conversation_busy_error(
                redis_client, e, organization_id=actor.organization_id, principal_id=principal_id, conversation_id=lock_key
            )
        return a_turn

    async def belongs_to(self, run: Optional[Run], messages, actor, principal_id: Optional[str], agent_id: str) -> None:
        """Whoever is refused, or lost the connection, can find the run."""
        await self._redis_client.set(f"{REDIS_RUN_ID_PREFIX}:{agent_id}", run.id if run else None)
        if run is None:
            return
        # two namespaces, so that one can't overwrite the other
        the_ids = {("request", self._request_token)} | {("raw", a_message.otid) for a_message in messages if a_message.otid}
        for a_namespace, an_id in the_ids:
            await self._redis_client.set_otid_run_mapping(
                an_id,
                run.id,
                organization_id=actor.organization_id,
                conversation_id=self._lock_key,
                principal_id=principal_id,
                namespace=a_namespace,
            )

    def goes_on_in(self, agent_loop, runs_manager, run_id: Optional[str], actor) -> None:
        async def _still_runs() -> bool:
            if run_id is None:
                return True
            return (await runs_manager.get_run_by_id(run_id=run_id, actor=actor)).status in (RunStatus.created, RunStatus.running)

        def _on_loss() -> None:
            agent_loop.has_lost_its_lock = True

        self._renewal = TheRenewal(
            self._redis_client, self._lock_key, the_lock_value(self.token, self._request_token), _still_runs, _on_loss
        )

    async def ends(self) -> None:
        if self._renewal is not None:
            await self._renewal.ends()
        await self._redis_client.release_conversation_lock(self._lock_key, token=self.token)


async def a_whole_turn(
    *,
    server,
    runs_manager,
    agent_id: str,
    agent,
    request,
    actor,
    run_type: str,
    conversation_id: Optional[str] = None,
    principal_id: Optional[str] = None,
    attribution=None,
    billing_context=None,
    request_start_timestamp_ns: Optional[int] = None,
) -> LettaResponse:
    from letta.server.rest_api.routers.v1.agents import _finalize_a_run

    a_turn = await TheOnlyTurn.take(conversation_id or agent_id, request.messages, actor, principal_id)
    run = result = agent_loop = run_update_metadata = None
    run_status = RunStatus.failed
    try:
        if settings.track_agent_run:
            run = await runs_manager.create_run(
                pydantic_run=Run(
                    agent_id=agent_id,
                    conversation_id=conversation_id,
                    background=False,
                    metadata={"run_type": run_type, "conversation_lock_token": a_turn.token},  # a stop frees the lock with it
                    request_config=LettaRequestConfig.from_letta_request(request),
                    # a revoked app stops the work, also the part that goes on after the request
                    principal_id=principal_id,
                ),
                actor=actor,
            )
        await a_turn.belongs_to(run, request.messages, actor, principal_id, agent_id)
        agent = await as_the_agent_is_now(server, agent, actor)
        agent._llm_timeout_seconds = request.llm_timeout_seconds
        agent_loop = AgentLoop.load(agent_state=agent, actor=actor, principal_id=principal_id, attribution=attribution)
        a_turn.goes_on_in(agent_loop, runs_manager, run.id if run else None, actor)
        result = await agent_loop.step(
            request.messages,
            max_steps=request.max_steps,
            run_id=run.id if run else None,
            use_assistant_message=request.use_assistant_message,
            request_start_timestamp_ns=request_start_timestamp_ns,
            include_return_message_types=request.include_return_message_types,
            client_tools=request.client_tools,
            client_skills=request.client_skills,
            override_system=request.override_system,
            **({"conversation_id": conversation_id} if conversation_id else {}),  # the older types know no conversations
            include_compaction_messages=request.include_compaction_messages,
            billing_context=billing_context,
        )
        run_status = result.stop_reason.stop_reason.run_status
        return result
    except Exception as e:
        run_update_metadata = {"error": the_sentence(e)}
        raise
    finally:
        try:
            if run is not None:
                await _finalize_a_run(
                    server=server,
                    run=run,
                    actor=actor,
                    result=result,
                    run_status=run_status,
                    run_update_metadata=run_update_metadata,
                    agent_loop=agent_loop,
                )
        finally:
            await a_turn.ends()
