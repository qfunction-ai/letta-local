"""The lock of a conversation lives as long as the run that took it.

It has a short life of its own, so a server that dies blocks the conversation for three minutes only.
While the run goes on, one task here renews it.
"""

import asyncio
from typing import Awaitable, Callable

from letta.log import describe_error, get_logger

logger = get_logger(__name__)

# what a renewal finds
OURS, TAKEN_AGAIN, SOMEONE_ELSES = "ours", "taken again", "someone else's"

_THE_LONGEST_PAUSE = 60.0


def keep_the_lock(
    redis_client, lock_key: str, lock_value: str, still_runs: Callable[[], Awaitable[bool]], on_loss: Callable[[], None]
) -> asyncio.Task:
    """Renews the lock until the run ends. Whoever starts it cancels it."""
    return asyncio.create_task(_keep(redis_client, lock_key, lock_value, still_runs, on_loss))


async def _keep(redis_client, lock_key, lock_value, still_runs, on_loss) -> None:
    from letta.data_sources.redis_client import conversation_lock_ttl_seconds, the_token_of

    while True:
        await asyncio.sleep(min(_THE_LONGEST_PAUSE, conversation_lock_ttl_seconds() / 4))
        try:
            # a stop frees the lock, and the turn can go on for a while: then the lock isn't ours any more
            if not await still_runs():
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
