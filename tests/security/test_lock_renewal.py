"""The renewal of a conversation's lock, without a server and without waiting."""

import asyncio
from types import SimpleNamespace

import pytest

from letta.data_sources import redis_client
from letta.services import in_process_lock, lock_renewal
from letta.services.lock_renewal import OURS, SOMEONE_ELSES, TAKEN_AGAIN


@pytest.fixture(autouse=True)
def the_pauses(monkeypatch):
    """How long the renewal wanted to wait each time."""
    the_pauses = []

    async def _pause(_is_over, the_seconds):
        the_pauses.append(the_seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(lock_renewal, "_pause", _pause)
    in_process_lock._clear_for_the_tests()
    yield the_pauses
    in_process_lock._clear_for_the_tests()


class _AClient:
    def __init__(self, *what_it_finds):
        self.what_it_finds, self.the_values, self.is_released = list(what_it_finds), [], []

    async def renew_conversation_lock(self, _the_key, the_value):
        self.the_values.append(the_value)
        if isinstance(found := self.what_it_finds.pop(0), Exception):
            raise found
        return found

    async def release_conversation_lock(self, _the_key, token):
        self.is_released.append(token)


def _runs_for(*the_answers):
    the_answers = list(the_answers)

    async def _still_runs():
        return the_answers.pop(0)

    return _still_runs


async def _keep(a_client, still_runs):
    the_losses = []
    await lock_renewal._keep(a_client, "a-conversation", "a-token|a-hash", still_runs, lambda: the_losses.append(True), asyncio.Event())
    return len(the_losses)


@pytest.mark.asyncio
async def test_it_goes_on_until_the_run_ends(the_pauses):
    a_client = _AClient(OURS, ConnectionError(), TAKEN_AGAIN, OURS)
    assert await _keep(a_client, _runs_for(True, True, True, True, True, False)) == 0
    assert a_client.the_values == ["a-token|a-hash"] * 4 and not a_client.is_released
    assert set(the_pauses) == {45.0}, "a quarter of the lock's life"


@pytest.mark.asyncio
async def test_it_ends_when_another_run_has_the_lock():
    a_client = _AClient(SOMEONE_ELSES)
    assert await _keep(a_client, _runs_for(True)) == 1
    assert not a_client.is_released


@pytest.mark.asyncio
async def test_a_run_that_was_stopped_gives_the_lock_back():
    """The stop came between the question and the renewal."""
    a_client = _AClient(TAKEN_AGAIN)
    assert await _keep(a_client, _runs_for(True, False)) == 0
    assert a_client.is_released == ["a-token"]


@pytest.mark.asyncio
async def test_a_row_that_cannot_be_read_ends_nothing():
    async def _still_runs(the_answers=[ConnectionError(), True, False]):
        if isinstance(an_answer := the_answers.pop(0), Exception):
            raise an_answer
        return an_answer

    a_client = _AClient(OURS)
    assert await _keep(a_client, _still_runs) == 0 and len(a_client.the_values) == 1


def test_the_lock_inside_the_process():
    assert in_process_lock.renew("a-conversation", "mine") == TAKEN_AGAIN
    assert in_process_lock.renew("a-conversation", "mine") == OURS
    assert in_process_lock.renew("a-conversation", "another") == SOMEONE_ELSES
    assert in_process_lock.the_holders_token("a-conversation") == "mine"


def test_the_value_is_the_same_for_all():
    assert redis_client.the_lock_value("a-token", "a-hash") == "a-token|a-hash"
    assert redis_client.the_lock_value("a-token") == "a-token"
    assert redis_client.the_token_of("a-token|a-hash") == redis_client.the_token_of("a-token") == "a-token"


@pytest.mark.asyncio
async def test_a_run_far_beyond_its_limit_gives_the_lock_up(monkeypatch):
    """It waits for a caller that doesn't read its answer. A long tool at the end of a run is no such case."""
    from letta.settings import settings

    monkeypatch.setattr(settings, "run_wall_clock_seconds", 900)
    the_times = iter([0, 890, 1190, 1210])
    monkeypatch.setattr(lock_renewal, "time", SimpleNamespace(monotonic=lambda: next(the_times)))
    a_client = _AClient(OURS, OURS)
    assert await _keep(a_client, _runs_for(True, True, True)) == 1
    assert len(a_client.the_values) == 2 and not a_client.is_released


@pytest.mark.asyncio
async def test_its_last_question_is_answered_before_the_lock_is_given_back(monkeypatch):
    """Cut off in the middle, it leaves a database connection behind that can block everybody else."""
    monkeypatch.undo()
    monkeypatch.setattr(redis_client, "conversation_lock_ttl_seconds", lambda: 0.04)
    the_steps = []

    async def _still_runs():
        the_steps.append("asks")
        await asyncio.sleep(0.2)
        the_steps.append("is answered")
        return False

    a_renewal = lock_renewal.TheRenewal(_AClient(), "a-conversation", "a-token|a-hash", _still_runs, lambda: None)
    await asyncio.sleep(0.05)
    await a_renewal.ends()
    assert the_steps == ["asks", "is answered"]
    # between two questions, nobody waits for it
    a_renewal = lock_renewal.TheRenewal(_AClient(), "a-conversation", "a-token|a-hash", _still_runs, lambda: None)
    await asyncio.wait_for(a_renewal.ends(), 0.1)
    assert len(the_steps) == 2
