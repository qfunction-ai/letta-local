"""The in-process conversation lock.

The Redis conversation lock is a DISTRIBUTED lock: it serialises the
turns on one conversation across the workers and the replicas.
Without Redis there is nothing to hold it, so the no-Redis client
holds THIS lock instead - the lock is taken for every client, and a
second turn on a busy conversation is refused rather than run
beside the first.

This is the lock for the case where there is no Redis. It is:

- **non-blocking**: the acquire is a try-set, never a wait. A busy
  conversation gets the same busy 409 the Redis lock gives, so a queued
  SDK retry cannot repeat the side effects;
- **token-checked on release**: the entry is removed only when the
  token matches, so a holder that already gave the lock up cannot
  delete the next holder's;
- **TTL-bounded as a backstop**: an entry older than the run wall
  clock plus a margin is reclaimable, so a holder that dies without
  releasing does not lock the conversation forever.

It is PER PROCESS: it serialises the turns within one worker, and it
cannot serialise across workers. So a deployment with more than one
worker and no Redis refuses the request with 503 rather than running
turns that can collide.
"""

import time
import uuid
from typing import Dict, Optional, Tuple


class InProcessLockBusy(Exception):
    """The conversation is busy in this process.

    The caller turns this into the same busy 409 the Redis lock gives.
    """

    def __init__(self, conversation_id: str, holder_token: Optional[str] = None):
        super().__init__(f"the conversation {conversation_id} is busy")
        self.conversation_id = conversation_id
        self.lock_holder_token = holder_token


# The entries: conversation id -> (token, taken at)
_the_locks: Dict[str, Tuple[str, float]] = {}


def _the_ttl_seconds() -> float:
    """The same life as that of the Redis lock."""
    from letta.data_sources.redis_client import conversation_lock_ttl_seconds

    return float(conversation_lock_ttl_seconds())


def acquire(conversation_id: str, token: Optional[str] = None) -> str:
    """Take the lock for the conversation, or raise InProcessLockBusy.

    The token is the RANDOM token: the release is checked against it, so
    it must be unique per acquisition.
    """
    the_token = token or str(uuid.uuid4())
    now = time.monotonic()
    the_ttl = _the_ttl_seconds()

    held = _the_locks.get(conversation_id)
    if held is not None:
        the_holder_token, taken_at = held
        if now - taken_at < the_ttl:
            raise InProcessLockBusy(conversation_id=conversation_id, holder_token=the_holder_token)
        # the holder died without releasing: the TTL is the backstop
        _the_locks.pop(conversation_id, None)

    _the_locks[conversation_id] = (the_token, now)
    return the_token


def release(conversation_id: str, token: Optional[str] = None) -> bool:
    """Release the lock, if this caller still holds it.

    The release is TOKEN-CHECKED: the entry is removed only when the
    token matches. Without the check, a holder whose lock had already
    been taken over would delete the new holder's.
    """
    held = _the_locks.get(conversation_id)
    if held is None:
        return False
    the_holder_token, _taken_at = held
    # the release is TOKEN-CHECKED, and a release with NO token
    # refuses: without the token, the caller cannot show it still
    # holds the lock, and a holder that already gave the lock up
    # would otherwise delete the next holder's.
    if not token or token != the_holder_token:
        return False
    _the_locks.pop(conversation_id, None)
    return True


def renew(conversation_id: str, token: str) -> str:
    """As the renewal in Redis: extended, taken again if nobody has it, or left alone."""
    from letta.services.lock_renewal import OURS, SOMEONE_ELSES, TAKEN_AGAIN

    was_held = is_held(conversation_id)
    if was_held and _the_locks[conversation_id][0] != token:
        return SOMEONE_ELSES
    _the_locks[conversation_id] = (token, time.monotonic())
    return OURS if was_held else TAKEN_AGAIN


def is_held(conversation_id: str) -> bool:
    """Whether the conversation is locked in this process."""
    held = _the_locks.get(conversation_id)
    if held is None:
        return False
    _the_holder_token, taken_at = held
    if time.monotonic() - taken_at >= _the_ttl_seconds():
        _the_locks.pop(conversation_id, None)
        return False
    return True


def the_holders_token(conversation_id: str) -> Optional[str]:
    """The token of the conversation's current holder, if any."""
    held = _the_locks.get(conversation_id)
    if held is None:
        return None
    return held[0]


def _clear_for_the_tests() -> None:
    """The registry, emptied.

    Only for a test that wants a clean slate: the locks are per
    process, so a test that leaves one behind would make the next one
    see a busy conversation.
    """
    _the_locks.clear()
