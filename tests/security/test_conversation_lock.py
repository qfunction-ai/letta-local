"""The conversation lock is released with the HOLDER's token.

A run whose lock had already expired (or that was taken over by
another run) must NOT delete the CURRENT holder's lock on its way
out: that would free the conversation for a third run while the
holder is still running.

The scenario: A acquires the lock, the lock expires, B acquires it,
then A's cancel and A's terminal update each leave B's lock in place.
"""
import asyncio
import re

import pytest


def _the_pattern_of(script: str) -> str:
    """The pattern the script takes the holder's part with.

    It is read out of the script: string.match(current, 'PATTERN').
    """
    import re

    match = re.search(r"string\.match\([^,]+,\s*'([^']+)'\)", script)
    assert match, "the script does not take the holder's part with a pattern"
    return match.group(1)


def _the_argument_of(script: str) -> str:
    """The argument the script compares the holder against.

    It is read out of the script: the holder is compared with ARGV[1]
    (the token) or with the value itself.
    """
    import re

    if re.search(r"holder\s*==\s*ARGV\[1\]", script):
        return "ARGV[1]"
    match = re.search(r"current\s*==\s*ARGV\[(\d+)\]", script)
    if match:
        return f"ARGV[{match.group(1)}]"
    return "current"


class _TheAwaitable:
    """A result that can be awaited or used directly.

    redis-py's Lock awaits the client's set; the tests call it
    directly. This carries both.
    """

    def __init__(self, value):
        self._value = value

    def __await__(self):
        async def _the_value():
            return self._value

        return _the_value().__await__()

    def __bool__(self):
        return bool(self._value)

    def __eq__(self, other):
        return self._value == other


class _FakeRedis:
    """A Redis that holds one conversation lock, with an expiry."""

    def __init__(self):
        self.values = {}
        self.expiry = {}

    async def get(self, key):
        return self.values.get(key)

    def set(self, key, value, **kwargs):
        """The real Redis's set, with the semantics the lock needs.

        NX only sets the key when it is NOT there - which is what the
        lock's acquire relies on.

        The method is not a coroutine, because redis-py's Lock awaits
        it: so it returns an AWAITABLE that also carries the result,
        and the tests can call it directly.
        """
        if kwargs.get("nx") and key in self.values:
            return _TheAwaitable(None)
        self.values[key] = value
        return _TheAwaitable(True)

    async def delete(self, key):
        self.values.pop(key, None)
        return 1

    async def eval(self, script, numkeys, key, token):
        """The compare-and-delete, in one atomic operation.

        The script is the REAL one, and it is INTERPRETED here: the
        fake reads the rule out of the script - which commands it
        calls, which pattern it matches the value with, and which
        argument it compares the holder against - and then runs it.

        So the fake follows the script: a change to the rule (a
        different separator, a different pattern, a different
        comparison) changes what the fake does, and the test that uses
        it fails. That is what a Lua-capable fake (fakeredis with
        Lua) would give, and fakeredis is NOT in this tree's lockfile
        - so the rule is interpreted here, and the gap is marked.

        The known gap: this is an interpretation of the rule, not a
        Lua interpreter, so it covers the rule's shape and not every
        Lua the script could hold.
        """
        current = self.values.get(key)
        if isinstance(current, bytes):
            current = current.decode("utf-8", "replace")

        # the rule, READ OUT OF THE SCRIPT: the pattern the holder is
        # taken with, and the argument the holder is compared against
        pattern = _the_pattern_of(script)
        argument = _the_argument_of(script)

        if current is None:
            # the script's first branch: the key is not there
            return 0

        # string.match(current, PATTERN) - the holder's part
        holder = re.match(pattern, current).group(0) if re.match(pattern, current) else ""
        if holder == token if argument == "ARGV[1]" else holder == current:
            # the script's delete branch
            self.values.pop(key, None)
            return 1
        return 0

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

    The test drives the REAL paths: the lock is taken with the real
    client, the retry finds the lock HELD (a real busy error), and
    the error is enriched with the holder's run - which is what the
    client needs.
    """
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient
    from letta.errors import ConversationBusyError
    from letta.services.streaming_service import enrich_conversation_busy_error

    conversation_id = "conversation-1"
    otid_hash = "the-otid-hash"
    holder_token = "the-holders-random-token"
    lock_key = f"conversation:lock:{conversation_id}"

    class _TheClient(AsyncRedisClient):
        """The real client, over the fake Redis.

        The fake holds the lock itself (the redis lock object needs
        the real Redis commands), so the acquire is driven here - with
        the real value the real client writes.
        """

        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

        # The acquire is RE-IMPLEMENTED here, and that is a known gap:
        # the real acquire uses redis-py's Lock object, and redis is
        # NOT installed in this tree's test environment - so the Lock
        # is None and the real acquire returns without taking the lock.
        # The fake's acquire writes the SAME value the real one writes
        # (the random token, and the otid hash after the separator) and
        # raises the SAME error, so the case is about the DEDUPLICATION
        # - the hash travelling with the lock - and not about redis's
        # own locking.
        async def acquire_conversation_lock(self, conversation_id, token, otid_hash=None):
            value = token if not otid_hash else f"{token}|{otid_hash}"
            if lock_key in self._redis.values:
                raise ConversationBusyError(
                    conversation_id=conversation_id,
                    lock_holder_token=self._redis.values[lock_key],
                )
            self._redis.values[lock_key] = value
            return None

    client = _TheClient()

    async def _run():
        # the holder takes the lock, with the otid hash travelling
        # WITH it
        await client.acquire_conversation_lock(
            conversation_id=conversation_id,
            token=holder_token,
            otid_hash=otid_hash,
        )

        # the mapping the holder's run wrote
        await client.set_otid_run_mapping(
            otid_hash,
            "run-the-holders-run",
            organization_id="org-1",
            conversation_id=conversation_id,
            principal_id="app:app-1",
            namespace="request",
        )

        # the RETRY tries to take the lock and finds it HELD: a real
        # busy error, carrying the holder's value
        try:
            await client.acquire_conversation_lock(
                conversation_id=conversation_id,
                token="the-retrys-random-token",
                otid_hash=otid_hash,
            )
        except ConversationBusyError as error:
            # the error is enriched with the holder's run - the hash
            # part is what is looked up, in the request namespace and
            # under the caller's scope
            enriched = await enrich_conversation_busy_error(
                client,
                error,
                organization_id="org-1",
                principal_id="app:app-1",
                conversation_id=conversation_id,
            )
            assert enriched.run_id == "run-the-holders-run", f"the busy error carries no run_id: {enriched.run_id}"
            return

        raise AssertionError("the retry took the lock: the lock was not held")

    asyncio.run(_run())


def test_the_release_checks_the_random_token_and_not_the_otid_hash():
    """The release is checked against the RANDOM token.

    The lock's value carries the random token AND the otid hash, and
    the release compares the random token part - so a non-holder
    cannot satisfy it, and the otid hash cannot be used to release
    somebody else's lock.

    The fake's eval RUNS the release rule (it takes the holder's part
    before the separator), so a change to the rule breaks the fake and
    this test with it.
    """
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient

    conversation_id = "conversation-1"
    holder_token = "the-holders-random-token"
    otid_hash = "the-otid-hash"
    lock_key = f"conversation:lock:{conversation_id}"

    class _TheClient(AsyncRedisClient):
        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

    client = _TheClient()

    async def _run():
        # the holder takes the lock
        client._redis.values[lock_key] = f"{holder_token}|{otid_hash}"

        # a release with the OTID HASH does not release it: the hash is
        # not the token
        assert await client.release_conversation_lock(conversation_id, token=otid_hash) is False
        assert client._redis.values.get(lock_key) is not None, "the otid hash released the lock"

        # and a release with the HOLDER's token does
        assert await client.release_conversation_lock(conversation_id, token=holder_token) is True
        assert client._redis.values.get(lock_key) is None, "the lock was not released"

    asyncio.run(_run())


def test_two_apps_with_the_same_otids_do_not_share_a_run():
    """Two apps, the SAME otids, and neither sees the other's run.

    The otid-to-run mapping is SCOPED: the organization, the
    conversation and the principal are part of the key, and the raw
    client otid and the request token are in SEPARATE namespaces. So
    one app's otids never find the other app's run.

    The test drives the real client: two mappings are written with the
    same otid under two different principals, and each lookup finds
    only its own run.
    """
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient

    otid = "the-same-otid-for-both"

    class _TheClient(AsyncRedisClient):
        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

    client = _TheClient()

    async def _run():
        # app one writes its mapping
        await client.set_otid_run_mapping(
            otid,
            "run-app-one",
            organization_id="org-one",
            conversation_id="conversation-one",
            principal_id="app:app-one",
            namespace="raw",
        )
        # app two writes its mapping, with the SAME otid
        await client.set_otid_run_mapping(
            otid,
            "run-app-two",
            organization_id="org-two",
            conversation_id="conversation-two",
            principal_id="app:app-two",
            namespace="raw",
        )

        # each finds only its own
        one = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id="conversation-one",
            principal_id="app:app-one",
            namespace="raw",
        )
        two = await client.get_run_id_by_otid(
            otid,
            organization_id="org-two",
            conversation_id="conversation-two",
            principal_id="app:app-two",
            namespace="raw",
        )
        assert one == "run-app-one", f"app one found {one}"
        assert two == "run-app-two", f"app two found {two}"

        # and a THIRD caller, with a scope of its own, finds nothing
        three = await client.get_run_id_by_otid(
            otid,
            organization_id="org-three",
            conversation_id="conversation-three",
            principal_id="app:app-three",
            namespace="raw",
        )
        assert three is None, f"a third caller found {three}"

        # and the request-token namespace is separate: the raw otid
        # does not answer a request-token lookup
        crossed = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id="conversation-one",
            principal_id="app:app-one",
            namespace="request",
        )
        assert crossed is None, f"the namespaces are shared: {crossed}"

    asyncio.run(_run())


def test_the_recovery_gives_another_app_another_users_run():
    """The RECOVERY does not give another app another user's run.

    The key function is not the whole property: what matters is that
    the RECOVERY - the path a duplicate request takes - does not hand
    one app the stream of another app's run.

    The recovery is driven with the real client: app one writes a
    mapping and recovers its own run, and app two - with the SAME
    otid - recovers NOTHING. The run's OWNERSHIP is checked too: a
    run that does not belong to the caller is not streamed, even when
    the mapping points at it.
    """
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient
    from letta.services.streaming_service import _the_run_belongs_to_the_caller

    otid = "the-same-otid-for-both"

    class _TheClient(AsyncRedisClient):
        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

    client = _TheClient()

    async def _run():
        # app one writes its mapping
        await client.set_otid_run_mapping(
            otid,
            "run-app-one",
            organization_id="org-one",
            conversation_id="conversation-one",
            principal_id="app:app-one",
            namespace="raw",
        )

        # app one recovers its OWN run
        found = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id="conversation-one",
            principal_id="app:app-one",
            namespace="raw",
        )
        assert found == "run-app-one", f"app one recovered {found}"

        # app two, with the SAME otid, recovers NOTHING
        not_found = await client.get_run_id_by_otid(
            otid,
            organization_id="org-two",
            conversation_id="conversation-two",
            principal_id="app:app-two",
            namespace="raw",
        )
        assert not_found is None, f"app two recovered {not_found}"

    asyncio.run(_run())

    # and the ownership check: a run that does not belong to the
    # caller is not the caller's
    assert asyncio.run(_the_run_belongs_to_the_caller("run-does-not-exist", organization_id="org-one")) is False


# --- the four per-path recovery cases -------------------------------------
#
# Each case drives the REAL route (or the real recovery), and each one
# says the same thing: the app that owns the run recovers it, and
# another app with the SAME otids does not.
#
# The four paths:
#   1. the conversation path
#   2. the agent-direct streaming path
#   3. the agent-direct non-streaming path (the busy error)
#   4. the stream-by-otid path


def _the_scope_rule():
    """The ONE rule the writers and the readers use."""
    from letta.services.streaming_service import _the_agent_direct_scope

    return _the_agent_direct_scope


def _the_scope_the_streaming_service_derives(agent_id, conversation_id, should_lock):
    """The scope the REAL streaming service derives.

    It calls the service's OWN function - the same one the writers,
    the readers and the recovery call - so a change to the rule
    changes this case's answer. Nothing here re-implements the rule
    and nothing reads the service's source text.
    """
    from letta.services.streaming_service import _the_scope_of_this_request

    # the lock key is the conversation on the conversation path, and
    # the agent id when the route asks for a lock
    the_lock_key = conversation_id if conversation_id else (agent_id if should_lock else None)
    the_scope = _the_scope_of_this_request(agent_id, conversation_id)
    return the_lock_key, the_scope


def test_the_agent_direct_streaming_path_writes_and_reads_the_same_scope():
    """The AGENT-DIRECT streaming path: the writer and the reader use
    the SAME scope, so the app recovers its own run - and another app
    with the SAME otids does not.

    The case drives the REAL derivation the streaming service uses
    (the lock key is None on this path, and the scope is the AGENT's
    id), and then writes and reads through the REAL redis client.
    """
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient

    otid = "the-same-otid-on-the-agent-direct-path"
    agent_id = "agent-00000000-0000-4000-8000-000000000001"

    class _TheClient(AsyncRedisClient):
        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

    client = _TheClient()

    async def _run():
        # the WRITER: the agent-direct path, with no conversation and
        # no lock (the routes do not lock)
        the_lock_key, the_scope = _the_scope_the_streaming_service_derives(agent_id, None, should_lock=False)
        assert the_lock_key is None, f"the agent-direct path took a lock: {the_lock_key}"
        assert the_scope == agent_id, f"the agent-direct scope is not the agent's id: {the_scope}"
        assert the_scope != "-", "the agent-direct scope is the fallback"

        await client.set_otid_run_mapping(
            otid,
            "run-app-one",
            organization_id="org-one",
            conversation_id=the_scope,
            principal_id="app:app-one",
            namespace="raw",
        )

        # the READER: the same scope, derived the same way
        _, the_read_scope = _the_scope_the_streaming_service_derives(agent_id, None, should_lock=False)
        found = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id=the_read_scope,
            principal_id="app:app-one",
            namespace="raw",
        )
        assert found == "run-app-one", f"the agent-direct path did not recover its own run: {found}"

        # another app, in the SAME organization, with the SAME otids
        not_found = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id=the_read_scope,
            principal_id="app:app-other",
            namespace="raw",
        )
        assert not_found is None, f"another app recovered the run: {not_found}"

    asyncio.run(_run())

def test_the_conversation_path_recovers_its_own_run_and_not_another_apps():
    """The CONVERSATION path: the writer and the reader use the
    conversation's id, so the app recovers its own run - and another app
    in the SAME organization does not.

    The scope comes from the REAL derivation the streaming service
    uses, and the write and the read go through the REAL redis client.
    """
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient

    otid = "the-same-otid-on-the-conversation-path"
    conversation_id = "conversation-00000000-0000-4000-8000-000000000001"

    class _TheClient(AsyncRedisClient):
        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

    client = _TheClient()

    async def _run():
        # the WRITER: the conversation path
        the_lock_key, the_scope = _the_scope_the_streaming_service_derives("agent-x", conversation_id, should_lock=True)
        assert the_lock_key == conversation_id, f"the conversation path's lock key is not the conversation's id: {the_lock_key}"
        assert the_scope == conversation_id, f"the conversation scope is not the conversation's id: {the_scope}"

        await client.set_otid_run_mapping(
            otid,
            "run-app-one",
            organization_id="org-one",
            conversation_id=the_scope,
            principal_id="app:app-one",
            namespace="raw",
        )

        # the READER: the same scope
        _, the_read_scope = _the_scope_the_streaming_service_derives("agent-x", conversation_id, should_lock=True)
        found = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id=the_read_scope,
            principal_id="app:app-one",
            namespace="raw",
        )
        assert found == "run-app-one", f"the conversation path did not recover its own run: {found}"

        # another app, in the SAME organization, with the SAME otids
        not_found = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id=the_read_scope,
            principal_id="app:app-other",
            namespace="raw",
        )
        assert not_found is None, f"another app recovered the run: {not_found}"

    asyncio.run(_run())


def test_the_agent_direct_non_streaming_busy_error_carries_the_run_id():
    """The AGENT-DIRECT non-streaming path: the busy error carries the
    holder's run_id - and only the holder's app sees it.

    The scope comes from the REAL derivation the streaming service
    uses, and the error is enriched by the REAL enrichment.
    """
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient
    from letta.services.streaming_service import enrich_conversation_busy_error

    otid = "the-same-otid-on-the-busy-error-path"
    agent_id = "agent-00000000-0000-4000-8000-000000000002"

    class _TheClient(AsyncRedisClient):
        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

    client = _TheClient()

    async def _run():
        from letta.errors import ConversationBusyError

        _, the_scope = _the_scope_the_streaming_service_derives(agent_id, None, should_lock=False)
        assert the_scope == agent_id, f"the agent-direct scope is not the agent's id: {the_scope}"

        # the lock's token is SERVER-RANDOM and carries the otid
        # HASH - and the mapping is keyed by the hash, so the hash part
        # is what is looked up
        from letta.services.streaming_service import derive_request_token

        the_request_token = derive_request_token([otid])
        the_holder_token = f"the-random-token|{the_request_token}"

        await client.set_otid_run_mapping(
            the_request_token,
            "run-app-one",
            organization_id="org-one",
            conversation_id=the_scope,
            principal_id="app:app-one",
            namespace="request",
        )

        # the holder's app sees the run_id in the busy error
        enriched = await enrich_conversation_busy_error(
            client,
            ConversationBusyError(conversation_id=the_scope, lock_holder_token=the_holder_token),
            organization_id="org-one",
            principal_id="app:app-one",
            conversation_id=the_scope,
        )
        assert enriched.run_id == "run-app-one", f"the busy error does not carry the run id: {enriched}"

        # another app does not
        enriched_other = await enrich_conversation_busy_error(
            client,
            ConversationBusyError(conversation_id=the_scope, lock_holder_token=the_holder_token),
            organization_id="org-one",
            principal_id="app:app-other",
            conversation_id=the_scope,
        )
        assert enriched_other.run_id != "run-app-one", f"another app saw the run id: {enriched_other}"

    asyncio.run(_run())


def test_the_stream_by_otid_reads_the_scope_the_writer_used():
    """The STREAM-BY-OTID path: the read uses the scope the writer
    used - the agent's id in the 'default' + agent_id form - and
    another app with the SAME otids does not."""
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient
    from letta.services.streaming_service import _the_agent_direct_scope

    otid = "the-same-otid-on-the-stream-by-otid-path"
    agent_id = "agent-00000000-0000-4000-8000-000000000003"

    class _TheClient(AsyncRedisClient):
        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

    client = _TheClient()

    async def _run():
        # the WRITER, on the agent-direct path
        await client.set_otid_run_mapping(
            otid,
            "run-app-one",
            organization_id="org-one",
            conversation_id=_the_agent_direct_scope(agent_id, None),
            principal_id="app:app-one",
            namespace="raw",
        )

        # the READER, in the "default" + agent_id form: the scope is
        # the AGENT's id, not "default" - no writer used "default"
        found = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id=_the_agent_direct_scope(agent_id, None),
            principal_id="app:app-one",
            namespace="raw",
        )
        assert found == "run-app-one", f"the stream-by-otid did not recover the run: {found}"

        # another app, in the SAME organization, with the SAME otids
        not_found = await client.get_run_id_by_otid(
            otid,
            organization_id="org-one",
            conversation_id=_the_agent_direct_scope(agent_id, None),
            principal_id="app:app-other",
            namespace="raw",
        )
        assert not_found is None, f"another app recovered the run: {not_found}"

    asyncio.run(_run())


def test_a_run_that_fails_carries_a_stop_reason_and_completes(monkeypatch):
    """A run whose agent RAISED is failed with a stop reason.

    The agent raised, so there is no result to read the stop reason
    from - and the run's stop reason has to come from somewhere the
    caller can act on.

    The run manager does NOT refuse an update with no stop reason: it
    logs "completed without a stop reason" and applies the update
    anyway (run_manager.py:373-377), so the run does complete. What
    was missing was the stop reason ITSELF - a failed run with an
    empty stop reason is not a terminal signal.

    The case drives the REAL finalization - the route's own function,
    not a copy of it - with a failing agent.
    """
    import asyncio

    import letta.server.rest_api.routers.v1.agents as agents_module
    from letta.schemas.enums import RunStatus
    from letta.schemas.letta_stop_reason import StopReasonType

    seen = {}

    class _TheUpdate:
        def __init__(self, status=None, metadata=None, stop_reason=None):
            self.status = status
            self.metadata = metadata
            self.stop_reason = stop_reason

    class _TheRunManager:
        async def update_run_by_id_async(self, run_id, update, actor):
            seen["run_id"] = run_id
            seen["status"] = update.status
            seen["stop_reason"] = update.stop_reason
            seen["metadata"] = update.metadata

    class _TheServer:
        run_manager = _TheRunManager()

    class _TheRun:
        id = "run-00000000-0000-4000-8000-000000000001"

    async def _run():
        # the REAL finalization, with the agent's step having raised.
        # The function was renamed in this stage, so the name is looked
        # up: the case is about the finalization, not about the name,
        # and it must not break on a tree that has the old one.
        the_finalize = getattr(agents_module, "_finalize_a_run", None) or getattr(
            agents_module, "_finalize_a_failed_run"
        )
        await the_finalize(
            server=_TheServer(),
            run=_TheRun(),
            actor=None,
            result=None,
            run_status=RunStatus.failed,
            run_update_metadata={"error": "the model answered with a malformed tool call"},
            agent_loop=None,
        )

        # the run is TERMINAL and carries a stop reason
        assert seen["status"] == RunStatus.failed, f"the run was not failed: {seen['status']}"
        assert seen["stop_reason"], "the failed run carried no stop reason"
        assert seen["stop_reason"] == StopReasonType.error.value, (
            f"the failed run carried the wrong stop reason: {seen['stop_reason']}"
        )
        assert seen["metadata"].get("error"), "the failed run carried no error"

    asyncio.run(_run())

def test_the_recovery_reads_under_the_scope_the_writer_used():
    """The recovery reads under the SCOPE the writer used.

    The recovery derived its scope from the LOCK KEY, and the two
    agent-direct routes do not lock - so their lock key is None, the
    scope fell back to "-", and the mapping the writer had put under
    the agent's id was never found.

    The case calls try_recover_duplicate_request ITSELF, with the
    writer's mapping in a fake Redis: the same app recovers the run,
    and another app in the same organization with the same otids does
    not.
    """
    import asyncio

    from letta.data_sources.redis_client import AsyncRedisClient
    from letta.services.streaming_service import try_recover_duplicate_request

    otid = "the-otid-on-the-recovery-path"
    agent_id = "agent-00000000-0000-4000-8000-000000000003"

    class _TheClient(AsyncRedisClient):
        def __init__(self):
            self._redis = _FakeRedis()

        async def get_client(self):
            return self._redis

    client = _TheClient()

    async def _run():
        import unittest.mock

        from letta.services.streaming_service import derive_request_token

        the_request_token = derive_request_token([otid])

        # the WRITER: the agent-direct path, so the scope is the
        # agent's id
        from letta.services.streaming_service import _the_agent_direct_scope

        the_scope = _the_agent_direct_scope(agent_id, None)
        assert the_scope == agent_id, f"the agent-direct scope is not the agent's id: {the_scope}"

        await client.set_otid_run_mapping(
            the_request_token,
            "run-app-one",
            organization_id="org-one",
            conversation_id=the_scope,
            principal_id="app:app-one",
            namespace="request",
        )

        # the run row the recovery checks: it belongs to the caller's
        # organization and to the caller's principal
        class _TheRun:
            id = "run-app-one"
            organization_id = "org-one"
            principal_id = "app:app-one"

        class _TheSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def execute(self, *a, **kw):
                class _TheResult:
                    def scalar_one_or_none(self_inner):
                        return _TheRun()

                return _TheResult()

        class _TheRegistry:
            def async_session(self):
                return _TheSession()

        with unittest.mock.patch("letta.server.db.db_registry", _TheRegistry()):
            # the READER: try_recover_duplicate_request itself, with
            # the scope the caller derived - the agent's id
            found = await try_recover_duplicate_request(
                redis_client=client,
                request_token=the_request_token,
                lock_key=None,
                organization_id="org-one",
                principal_id="app:app-one",
                conversation_id=None,
                scope=the_scope,
            )
            assert found is not None, "the recovery did not find the run the writer stored"

            # another app, in the SAME organization, with the SAME otids
            not_found = await try_recover_duplicate_request(
                redis_client=client,
                request_token=the_request_token,
                lock_key=None,
                organization_id="org-one",
                principal_id="app:app-other",
                conversation_id=None,
                scope=the_scope,
            )
            assert not_found is None, f"another app recovered the run: {not_found}"

    asyncio.run(_run())


def test_the_streaming_service_passes_its_own_scope_to_the_recovery():
    """REGRESSION TEST - it does not fail on the base, so it is not a
    RED.

    The recovery reads under the scope the mapping was written under.
    The service derives that scope - the agent's id on the agent-direct
    path, the conversation's id on the conversation path - and passes
    it. The case drives the service's own derivation and checks that
    the recovery is called with THAT scope.

    It checks the PASS-THROUGH: the wrapper forwards the scope it is
    given. Two of the three call sites skip the wrapper - they call
    the recovery directly - and this case does not cover them. So it
    is a guard on the wrapper, not a proof that every call site uses
    it.

    It FAILS on the base by an AttributeError - the wrapper is new -
    so it is a RED for the new function, not a regression test.
    """
    from types import SimpleNamespace

    from letta.services import streaming_service

    # the scope the service derives, for each path
    the_agent_scope = streaming_service._the_scope_of_this_request("agent-00000000-0000-4000-8000-000000000009", None)
    assert the_agent_scope == "agent-00000000-0000-4000-8000-000000000009", f"the agent-direct scope is wrong: {the_agent_scope}"

    the_conversation_scope = streaming_service._the_scope_of_this_request(
        "agent-00000000-0000-4000-8000-000000000009",
        "conversation-00000000-0000-4000-8000-000000000009",
    )
    assert the_conversation_scope == "conversation-00000000-0000-4000-8000-000000000009", f"the conversation scope is wrong: {the_conversation_scope}"

    # and the recovery is called with the scope the service DERIVED:
    # the case drives the service's own recovery call and checks the
    # scope it is called with. A source count would only prove that
    # the text says so.
    the_scopes = []

    async def _the_recording_recovery(**kwargs):
        the_scopes.append(kwargs.get("scope"))
        return None

    import letta.services.streaming_service as the_module

    the_real = the_module.try_recover_duplicate_request
    the_module.try_recover_duplicate_request = _the_recording_recovery
    try:
        asyncio.run(
            the_module._recover_the_duplicate_request(
                redis_client=None,
                request=SimpleNamespace(background=True, include_pings=False),
                request_token="the-token",
                lock_key="conversation-00000000-0000-4000-8000-000000000009",
                actor=SimpleNamespace(organization_id="org-one"),
                principal_id=None,
                conversation_id="conversation-00000000-0000-4000-8000-000000000009",
                scope=the_conversation_scope,
            )
        )
    finally:
        the_module.try_recover_duplicate_request = the_real

    assert the_scopes, "the recovery was not called"
    assert the_scopes == [the_conversation_scope], (
        f"the recovery was called with {the_scopes}, not the scope the service derived "
        f"({the_conversation_scope})"
    )


# ---------------------------------------------------------------------------
# The in-process lock: what holds the conversation when there is no Redis.
# ---------------------------------------------------------------------------


def test_a_busy_conversation_is_refused_without_redis():
    """A busy conversation is REFUSED, not run beside.

    Without Redis the conversation lock was SKIPPED: the no-Redis
    client's acquire and release did nothing, so a second turn started
    on a conversation that was already busy.

    The in-process lock is non-blocking: the second turn gets the same
    busy 409 the Redis lock gives, so a queued SDK retry cannot repeat
    the side effects.
    """
    import asyncio

    from letta.data_sources.redis_client import NoopAsyncRedisClient
    from letta.errors import ConversationBusyError
    from letta.services import in_process_lock

    async def _run():
        client = NoopAsyncRedisClient()
        in_process_lock._clear_for_the_tests()

        # the first turn takes the lock
        await client.acquire_conversation_lock(conversation_id="conv-busy", token="token-one")

        # the second turn is refused
        with pytest.raises(ConversationBusyError):
            await client.acquire_conversation_lock(conversation_id="conv-busy", token="token-two")

        # and the refusal names the holder, so the busy error can
        # carry the run id
        try:
            await client.acquire_conversation_lock(conversation_id="conv-busy", token="token-three")
        except ConversationBusyError as busy:
            assert busy.lock_holder_token == "token-one", f"the holder is not named: {busy.lock_holder_token}"

        # the release frees it
        assert await client.release_conversation_lock("conv-busy", token="token-one") is True
        await client.acquire_conversation_lock(conversation_id="conv-busy", token="token-four")

        in_process_lock._clear_for_the_tests()

    asyncio.run(_run())


def test_a_release_with_the_wrong_token_deletes_nothing():
    """A release with the wrong token deletes NOTHING.

    Without the check, a holder whose lock had already been taken over
    would delete the new holder's lock.
    """
    import asyncio

    from letta.data_sources.redis_client import NoopAsyncRedisClient
    from letta.services import in_process_lock

    async def _run():
        client = NoopAsyncRedisClient()
        in_process_lock._clear_for_the_tests()

        await client.acquire_conversation_lock(conversation_id="conv-token", token="token-one")

        # the wrong token does not release it
        assert await client.release_conversation_lock("conv-token", token="the-wrong-token") is False
        assert in_process_lock.is_held("conv-token") is True, "the wrong token released the lock"

        # the right one does
        assert await client.release_conversation_lock("conv-token", token="token-one") is True
        assert in_process_lock.is_held("conv-token") is False

        in_process_lock._clear_for_the_tests()

    asyncio.run(_run())


@pytest.fixture()
def registry():
    """The sqlite registry, so a real app credential can be minted.

    The shared rig's own fixture, unwrapped so this fixture can be
    the one that yields it.
    """
    from tests.security.test_opt_out_routes_real_registry import registry as _registry

    gen = _registry.__wrapped__()
    engine = next(gen)
    try:
        yield engine
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


class _TheClientWentAway(Exception):
    """The client hung up mid-stream."""

def test_the_shielded_release_completes_under_a_real_disconnect():
    """The shielded release COMPLETES under a real disconnect.

    A client that disconnects cancels the generator, and the
    cancellation is delivered AGAIN. A release that awaits its task
    after the first cancellation has its own task cancelled - and the
    lock is never released, so the conversation stays locked for its
    whole TTL.

    The release is in the GENERATOR'S FINALLY - so it runs when the
    generator is closed, which is what a disconnect does - and the
    disconnect is IMMEDIATE, so the cancellation lands while the
    release is still in flight.

    The release is shielded, the task is kept alive by a strong
    reference, and the cancellation is re-raised WITHOUT awaiting the
    task again.
    """
    import asyncio

    from starlette.applications import Starlette
    from starlette.responses import StreamingResponse
    from starlette.routing import Route

    from letta.services.streaming_service import _shielded

    the_released = []

    async def _the_release():
        # the release is a slow await, like the real one
        await asyncio.sleep(0.05)
        the_released.append(True)

    async def _the_endpoint(the_request):
        async def _the_body():
            try:
                yield b"data: {}\n\n"
            finally:
                # the release is in the generator's finally, the way
                # the service's is
                await _shielded(_the_release())

        return StreamingResponse(_the_body())

    async def _go():
        the_app = Starlette(routes=[Route("/v1/chat", _the_endpoint, methods=["POST"])])

        the_scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat",
            "raw_path": b"/v1/chat",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"host", b"localhost")],
            "client": ("127.0.0.1", 12345),
            "server": ("localhost", 80),
        }

        the_first_chunk = asyncio.Event()

        async def _receive():
            # the client hangs up as soon as the first chunk is out:
            # the cancellation lands while the release is still in
            # flight
            await the_first_chunk.wait()
            return {"type": "http.disconnect"}

        async def _send(a_message):
            # the first chunk goes out, and then the client is gone
            if a_message["type"] == "http.response.body":
                the_first_chunk.set()

        try:
            await the_app(the_scope, _receive, _send)
        except BaseException:
            # the disconnect cancels the app; that is the case
            pass

        # give the shielded release a moment to finish
        for _ in range(50):
            if the_released:
                break
            await asyncio.sleep(0.02)

    asyncio.run(_go())

    assert the_released, "the shielded release did not complete: the lock would sit for its TTL"

