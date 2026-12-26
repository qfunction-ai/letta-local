"""The lock of a conversation lives as long as the run that took it.

It has a short life of its own, so a server that dies blocks the conversation for three minutes only.
While the run goes on, one task here renews it.
"""

import asyncio
import time
from typing import Awaitable, Callable, Optional

from letta.errors import ConversationBusyError
from letta.log import describe_error, get_logger
from letta.schemas.message import MessageCreateType

logger = get_logger(__name__)

# what a renewal finds
OURS, TAKEN_AGAIN, SOMEONE_ELSES = "ours", "taken again", "someone else's"

_THE_LONGEST_PAUSE = 60.0
# A run ends at its time limit, or after the tool that it runs then. One that is still there
# waits for a caller that doesn't read its answer, and it doesn't keep the conversation for that.
_SECONDS_AFTER_ITS_LIMIT = 300.0
_SECONDS_FOR_AN_ANSWER = 3.0
_SECONDS_FOR_THE_LAST_QUESTION = 5.0


async def take_the_lock(redis_client, messages, actor, *, conversation_id: str, token: str, otid_hash: Optional[str]) -> None:
    """An answer to an approval, or a tool's result, waits a moment for the turn that asked for it.

    An app that reads a stream knows of the call before that turn has ended. The second of two
    equal answers waits here too, and then nobody waits for it any more: it's refused, as if it hadn't waited.
    """
    is_an_answer = bool(messages) and all(a_message.type != MessageCreateType.message for a_message in messages)
    the_end, the_refusal = time.monotonic() + (_SECONDS_FOR_AN_ANSWER if is_an_answer else 0.0), None
    while True:
        try:
            await redis_client.acquire_conversation_lock(conversation_id=conversation_id, token=token, otid_hash=otid_hash)
            break
        except ConversationBusyError as e:
            if time.monotonic() >= the_end:
                raise
            the_refusal = e
            await asyncio.sleep(0.1)
    if the_refusal is None:
        return
    try:
        is_waited_for = await _is_waiting_for_an_answer(conversation_id, actor)
    except BaseException:
        await redis_client.release_conversation_lock(conversation_id, token=token)
        raise
    if not is_waited_for:
        await redis_client.release_conversation_lock(conversation_id, token=token)
        raise the_refusal


async def _is_waiting_for_an_answer(lock_key: str, actor) -> bool:
    """Whether the last message of the conversation, or of the agent's own one, is a request for an approval."""
    from sqlalchemy import select

    from letta.orm.agent import Agent
    from letta.server.db import db_registry
    from letta.services.conversation_manager import ConversationManager
    from letta.services.message_manager import MessageManager

    if lock_key.startswith("agent-"):
        async with db_registry.async_session() as session:
            the_ids = await session.scalar(select(Agent.message_ids).where(Agent.id == lock_key, Agent.organization_id == actor.organization_id))
        the_last = await MessageManager().get_message_by_id_async(message_id=the_ids[-1], actor=actor) if the_ids else None
    else:
        the_last = ((await ConversationManager().get_messages_for_conversation(conversation_id=lock_key, actor=actor)) or [None])[-1]
    return the_last is not None and the_last.is_approval_request()


async def as_the_agent_is_now(server, the_agent, actor):
    """The agent that was read before its lock was taken can be from before the last turn.

    With its old list of messages, the last turn would vanish from the context. The
    model that was chosen for this request stays.
    """
    the_new_one = await server.agent_manager.get_agent_by_id_async(
        the_agent.id,
        actor,
        include_relationships=["memory", "multi_agent_group", "sources", "tool_exec_environment_variables", "tools", "tags"],
    )
    return the_new_one.model_copy(update={"llm_config": the_agent.llm_config})


class TheRenewal:
    """Renews a lock until the run ends. Whoever starts it ends it, before the lock is given back."""

    def __init__(self, redis_client, lock_key: str, lock_value: str, still_runs: Callable[[], Awaitable[bool]], on_loss: Callable[[], None]):
        self._is_over = asyncio.Event()
        self._task = asyncio.create_task(_keep(redis_client, lock_key, lock_value, still_runs, on_loss, self._is_over))

    async def ends(self) -> None:
        """It isn't cut off in the middle of a question: a database connection doesn't take that well, and a
        renewal that's on its way could take the lock again after it was given back."""
        self._is_over.set()
        await asyncio.wait({self._task}, timeout=_SECONDS_FOR_THE_LAST_QUESTION)
        self._task.cancel()


async def _pause(is_over: asyncio.Event, the_seconds: float) -> None:
    try:
        await asyncio.wait_for(is_over.wait(), the_seconds)
    except TimeoutError:
        pass


async def _keep(redis_client, lock_key, lock_value, still_runs, on_loss, is_over) -> None:
    from letta.data_sources.redis_client import conversation_lock_ttl_seconds, the_token_of
    from letta.settings import settings

    the_start = time.monotonic()
    while True:
        await _pause(is_over, min(_THE_LONGEST_PAUSE, conversation_lock_ttl_seconds() / 4))
        if is_over.is_set():
            return
        try:
            # a stop frees the lock, and the turn can go on for a while: then the lock isn't ours any more
            if not await still_runs():
                return
            the_limit = settings.run_wall_clock_seconds
            if the_limit and time.monotonic() - the_start > the_limit + _SECONDS_AFTER_ITS_LIMIT:
                logger.warning("A run is still there long after its time limit. It gives up the lock of its conversation.")
                on_loss()
                return
            what_it_found = await redis_client.renew_conversation_lock(lock_key, lock_value)
            if what_it_found == SOMEONE_ELSES:
                logger.warning("A run lost the lock of its conversation to another one and ends.")
                on_loss()
                return
            if what_it_found == TAKEN_AGAIN and not await still_runs():
                # it was stopped just now
                await redis_client.release_conversation_lock(lock_key, token=the_token_of(lock_value))
                return
        except Exception as e:
            # nobody can tell whose it is: the run goes on, and the next renewal asks again
            logger.warning(f"The lock of a conversation couldn't be renewed: {describe_error(e)}")
