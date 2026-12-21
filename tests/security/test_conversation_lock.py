"""The conversation lock is released with the HOLDER's token.

A run whose lock had already expired (or that was taken over by
another run) must NOT delete the CURRENT holder's lock on its way
out: that would free the conversation for a third run while the
holder is still running.

The scenario: A acquires the lock, the lock expires, B acquires it,
then A's cancel and A's terminal update each leave B's lock in place.
"""
import asyncio


class _FakeRedis:
    """A Redis that holds one conversation lock, with an expiry."""

    def __init__(self):
        self.values = {}
        self.expiry = {}

    async def get(self, key):
        return self.values.get(key)

    def set(self, key, value, **kwargs):
        self.values[key] = value
        return True

    async def delete(self, key):
        self.values.pop(key, None)
        return 1

    async def eval(self, script, numkeys, key, token):
        """The compare-and-delete, in one atomic operation."""
        current = self.values.get(key)
        if current is None:
            return 0
        if isinstance(current, bytes):
            current = current.decode("utf-8", "replace")
        if current != token:
            return 0
        self.values.pop(key, None)
        return 1

    def expire(self, key):
        """The lock expires: the key is gone, but the holder still
        thinks it holds it."""
        self.values.pop(key, None)


def _the_client(fake):
    from letta.data_sources.redis_client import AsyncRedisClient

    client = AsyncRedisClient.__new__(AsyncRedisClient)

    async def _get_client():
        return fake

    client.get_client = _get_client
    return client


def _the_run_id():
    """A run id in the format the run manager accepts."""
    import uuid

    return f"run-{uuid.uuid4()}"


def _the_actor():
    """A real User: the run manager type-checks it."""
    from letta.schemas.user import User

    return User(id="user-0123abcd", name="test")


def _the_value(fake, key):
    """The value the fake holds at the key."""
    return asyncio.run(fake.get(key))


def _the_lock_key(conversation_id):
    from letta.constants import CONVERSATION_LOCK_PREFIX

    return f"{CONVERSATION_LOCK_PREFIX}{conversation_id}"


def test_a_release_without_the_holder_token_leaves_a_held_lock_alone():
    """A release with NO token never deletes a lock that is held.

    Without the holder's token there is no way to tell whether the
    lock is still ours, so the lock is left to expire.
    """
    fake = _FakeRedis()
    client = _the_client(fake)
    key = _the_lock_key("conv-1")

    # B holds the lock
    fake.set(key, "token-b")

    released = asyncio.run(client.release_conversation_lock("conv-1", token=None))

    assert released is False, "a release with no token reported a release"
    assert _the_value(fake, key) == "token-b", "a release with no token deleted the held lock"


def test_a_release_with_a_stale_token_leaves_the_new_holder_lock_alone():
    """A release with A's token, after B took the lock, leaves B's lock
    in place."""
    fake = _FakeRedis()
    client = _the_client(fake)
    key = _the_lock_key("conv-1")

    # A acquired it, it expired, B acquired it
    fake.set(key, "token-a")
    fake.expire(key)
    fake.set(key, "token-b")

    released = asyncio.run(client.release_conversation_lock("conv-1", token="token-a"))

    assert released is False, "a stale token reported a release"
    assert _the_value(fake, key) == "token-b", "a stale token deleted the new holder's lock"


def test_a_release_with_the_holder_token_releases_the_lock():
    """The holder's own token releases the lock."""
    fake = _FakeRedis()
    client = _the_client(fake)
    key = _the_lock_key("conv-1")

    fake.set(key, "token-a")

    released = asyncio.run(client.release_conversation_lock("conv-1", token="token-a"))

    assert released is True, "the holder's own token did not release the lock"
    assert _the_value(fake, key) is None, "the lock is still held after the holder released it"


def test_a_cancelled_run_does_not_delete_the_new_holder_lock():
    """A's CANCEL, after B took the lock, leaves B's lock in place.

    The cancel goes through the run manager, which releases the lock
    with the holder's token - read back from the run's own metadata.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    fake = _FakeRedis()
    key = _the_lock_key("conv-1")

    # A holds it, it expires, B takes it
    fake.set(key, "token-a")
    fake.expire(key)
    fake.set(key, "token-b")

    from letta.schemas.run import RunStatus, RunUpdate

    run = MagicMock()
    run.metadata_ = {"conversation_lock_token": "token-a"}
    run.conversation_id = "conv-1"
    run.callback_url = None
    run.completed_at = None
    run.status = RunStatus.running
    run.stop_reason = None
    run.agent_id = "agent-1"

    async def _read_async(db_session=None, identifier=None, actor=None):
        return run

    async def _update_async(db_session=None, actor=None, no_commit=None, no_refresh=None):
        return None

    run.read_async = _read_async
    run.update_async = _update_async
    run.to_pydantic = MagicMock()

    from letta.services.run_manager import RunManager

    manager = RunManager.__new__(RunManager)
    # the manager's collaborators: the step list and the agent's last
    # stop reason are read after the release
    manager.step_manager = MagicMock()
    manager.step_manager.list_steps_async = AsyncMock(return_value=[])
    manager.agent_manager = MagicMock()
    manager.agent_manager.update_agent_async = AsyncMock(return_value=None)
    manager.message_manager = MagicMock()
    manager.message_manager.get_messages_by_ids_async = AsyncMock(return_value=[])
    manager.message_manager.list_messages = AsyncMock(return_value=[])

    with (
        patch("letta.services.run_manager.db_registry") as registry,
        patch("letta.services.run_manager.RunModel") as run_model,
        patch("letta.services.run_manager.RunMetricsModel") as metrics_model,
        patch("letta.services.run_manager.get_redis_client", AsyncMock(return_value=_the_client(fake))),
    ):
        run_model.read_async = AsyncMock(return_value=run)
        metrics = MagicMock()
        metrics.run_start_ns = None
        metrics.update_async = AsyncMock(return_value=None)
        metrics_model.read_async = AsyncMock(return_value=metrics)
        registry.async_session = MagicMock()
        registry.async_session.return_value.__aenter__ = AsyncMock(return_value=MagicMock())
        registry.async_session.return_value.__aexit__ = AsyncMock(return_value=None)

        asyncio.run(
            manager.update_run_by_id_async(
                run_id=_the_run_id(),
                update=RunUpdate(status=RunStatus.cancelled),
                actor=_the_actor(),
                conversation_id="conv-1",
            )
        )

    assert _the_value(fake, key) == "token-b", "the cancel deleted the new holder's lock"


def test_a_terminal_update_does_not_delete_the_new_holder_lock():
    """A's TERMINAL UPDATE, after B took the lock, leaves B's lock in
    place."""
    from unittest.mock import AsyncMock, MagicMock, patch

    fake = _FakeRedis()
    key = _the_lock_key("conv-1")

    fake.set(key, "token-a")
    fake.expire(key)
    fake.set(key, "token-b")

    from letta.schemas.run import RunStatus, RunUpdate

    run = MagicMock()
    run.metadata_ = {"conversation_lock_token": "token-a"}
    run.conversation_id = "conv-1"
    run.callback_url = None
    run.completed_at = None
    run.status = RunStatus.running
    run.stop_reason = None
    run.agent_id = "agent-1"

    async def _read_async(db_session=None, identifier=None, actor=None):
        return run

    async def _update_async(db_session=None, actor=None, no_commit=None, no_refresh=None):
        return None

    run.read_async = _read_async
    run.update_async = _update_async
    run.to_pydantic = MagicMock()

    from letta.services.run_manager import RunManager

    manager = RunManager.__new__(RunManager)
    # the manager's collaborators: the step list and the agent's last
    # stop reason are read after the release
    manager.step_manager = MagicMock()
    manager.step_manager.list_steps_async = AsyncMock(return_value=[])
    manager.agent_manager = MagicMock()
    manager.agent_manager.update_agent_async = AsyncMock(return_value=None)
    manager.message_manager = MagicMock()
    manager.message_manager.get_messages_by_ids_async = AsyncMock(return_value=[])
    manager.message_manager.list_messages = AsyncMock(return_value=[])

    with (
        patch("letta.services.run_manager.db_registry") as registry,
        patch("letta.services.run_manager.RunModel") as run_model,
        patch("letta.services.run_manager.RunMetricsModel") as metrics_model,
        patch("letta.services.run_manager.get_redis_client", AsyncMock(return_value=_the_client(fake))),
    ):
        run_model.read_async = AsyncMock(return_value=run)
        metrics = MagicMock()
        metrics.run_start_ns = None
        metrics.update_async = AsyncMock(return_value=None)
        metrics_model.read_async = AsyncMock(return_value=metrics)
        registry.async_session = MagicMock()
        registry.async_session.return_value.__aenter__ = AsyncMock(return_value=MagicMock())
        registry.async_session.return_value.__aexit__ = AsyncMock(return_value=None)

        asyncio.run(
            manager.update_run_by_id_async(
                run_id=_the_run_id(),
                update=RunUpdate(status=RunStatus.completed),
                actor=_the_actor(),
                conversation_id="conv-1",
            )
        )

    assert _the_value(fake, key) == "token-b", "the terminal update deleted the new holder's lock"


def test_an_unlimited_runs_lock_lives_the_default_ttl(monkeypatch):
    """A run with NO limit gets the DEFAULT TTL.

    The wall clock of 0 means the run has no limit: it runs until it
    is done. A short TTL would end the lock while the run still holds
    it, and a second request would take the same lock.
    """
    from letta.data_sources.redis_client import conversation_lock_ttl_seconds
    from letta.settings import settings

    monkeypatch.setenv("LETTA_RUN_WALL_CLOCK_SECONDS", "0")
    monkeypatch.setattr(settings, "run_wall_clock_seconds", 0)
    assert conversation_lock_ttl_seconds() == 960, conversation_lock_ttl_seconds()


def test_the_lock_ttl_is_read_from_the_settings_at_acquire_time(monkeypatch):
    """The TTL follows the run wall clock, read when the lock is
    TAKEN - not when the constants module was imported."""
    from letta.data_sources.redis_client import conversation_lock_ttl_seconds

    # monkeypatch restores both the environment and the setting, so a
    # failure cannot leave either changed
    monkeypatch.setenv("LETTA_RUN_WALL_CLOCK_SECONDS", "1800")
    from letta.settings import settings

    monkeypatch.setattr(settings, "run_wall_clock_seconds", 1800)
    assert conversation_lock_ttl_seconds() == 1860, (
        f"the TTL did not follow the run wall clock: {conversation_lock_ttl_seconds()}"
    )


def test_a_same_otid_retry_that_loses_the_race_recovers_the_holders_run():
    """A SAME-OTID retry that loses the race recovers the holder's run.

    The lock's token is RANDOM (the release is checked against it), so
    the otid hash travels WITH the lock - it is what recognises the
    holder as the SAME request. Without it a retry that lost the race
    would get a 409 with no run_id, and the client would have to start
    over.
    """
    from letta.services.streaming_service import _the_otid_hash_of

    request_token = "the-otid-hash"
    lock_token = "a-random-token"

    # the lock's value carries both
    value = f"{lock_token}|{request_token}"
    assert _the_otid_hash_of(value) == request_token, "the otid hash is not readable from the lock's value"

    # and the random token is still what the release checks
    from letta.data_sources.redis_client import _RELEASE_LOCK_IF_TOKEN_MATCHES

    assert "string.match(current, '^([^|]*)')" in _RELEASE_LOCK_IF_TOKEN_MATCHES, "the release does not read the random token part"

    # the DEDUPLICATION compares the otid hash
    assert _the_otid_hash_of(value) == request_token
    # and a DIFFERENT request's hash does not match it
    assert _the_otid_hash_of(f"{lock_token}|another-otids-hash") != request_token
