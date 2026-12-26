"""The requests to the model that runs wait for, and who ends them."""

import asyncio
import gc

import pytest

from letta.errors import LLMRequestStoppedError, LLMTimeoutError
from letta.llm_api import open_requests
from letta.llm_api.open_requests import THE_RUN, Stoppable


@pytest.fixture
def the_questions(monkeypatch):
    """What the watcher asks, and which runs it's told are stopped."""

    class _TheQuestions(list):
        stopped, error = set(), None

    the_questions = _TheQuestions()

    async def _the_stopped_of(the_runs):
        the_questions.append(the_runs)
        if the_questions.error:
            raise the_questions.error
        return the_questions.stopped & the_runs

    monkeypatch.setattr(open_requests, "_the_stopped_of", _the_stopped_of)
    monkeypatch.setattr(open_requests, "_SECONDS_BETWEEN_TWO_QUESTIONS", 0.05)
    open_requests._the_open_ones.clear()
    yield the_questions
    open_requests._the_open_ones.clear()


def _a_wait_of(a_run, the_seconds=5.0):
    THE_RUN.set(a_run)
    a_request = Stoppable()
    return a_request, asyncio.create_task(a_request.wait_for(asyncio.sleep(the_seconds, "the answer")))


@pytest.mark.asyncio
async def test_one_question_for_all_and_none_when_nothing_is_open(the_questions):
    the_waits = [_a_wait_of(f"run-{i}") for i in range(50)]
    await asyncio.sleep(0.22)
    assert 3 <= len(the_questions) <= 6 and the_questions[0] == {f"run-{i}" for i in range(50)}
    the_questions.stopped = {"run-7"}
    with pytest.raises(LLMRequestStoppedError):
        await asyncio.wait_for(the_waits[7][1], 1)
    assert not any(a_task.done() for i, (_, a_task) in enumerate(the_waits) if i != 7)
    for a_request, a_task in the_waits:
        a_task.cancel()
        a_request.close()
    await asyncio.sleep(0.12)
    the_count = len(the_questions)
    await asyncio.sleep(0.15)
    assert len(the_questions) == the_count, "it asks although nothing is open"
    # and it begins again
    a_request, a_task = _a_wait_of("run-new", 0.12)
    assert await a_task == "the answer" and the_questions[-1] == {"run-new"}


@pytest.mark.asyncio
async def test_a_question_without_an_answer_stops_nothing(the_questions):
    the_questions.error = ConnectionError("no answer")
    _a_request, a_task = _a_wait_of("a-run", 0.2)
    assert await a_task == "the answer" and len(the_questions) > 1


@pytest.mark.asyncio
async def test_a_stop_between_two_waits_counts_for_the_next_one(the_questions):
    a_request, a_task = _a_wait_of("a-run", 0)
    assert await a_task == "the answer"
    open_requests.stop_the_requests_of("a-run")
    await asyncio.sleep(0)
    has_begun = []

    async def _the_next_piece():
        has_begun.append(True)

    with pytest.raises(LLMRequestStoppedError):
        await a_request.wait_for(_the_next_piece())
    assert not has_begun


@pytest.mark.asyncio
async def test_someone_elses_timeout_and_cancellation_stay_what_they_are(the_questions):
    async def _times_out():
        raise TimeoutError("the server's own")

    THE_RUN.set("a-run")
    with pytest.raises(TimeoutError, match="the server's own"):
        await Stoppable().wait_for(_times_out())
    _a_request, a_task = _a_wait_of("a-run")
    await asyncio.sleep(0)
    a_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await a_task


@pytest.mark.asyncio
async def test_a_forgotten_request_is_watched_no_longer(the_questions):
    THE_RUN.set("a-run")
    a_request = Stoppable()
    await asyncio.sleep(0.08)
    assert the_questions
    del a_request
    gc.collect()
    await asyncio.sleep(0.08)
    the_count = len(the_questions)
    await asyncio.sleep(0.12)
    assert len(the_questions) == the_count


@pytest.mark.asyncio
async def test_a_request_of_no_run_is_not_watched(the_questions):
    THE_RUN.set(None)
    assert await Stoppable().wait_for(asyncio.sleep(0.12, "the answer")) == "the answer" and not the_questions


@pytest.mark.asyncio
async def test_a_connection_that_does_not_close_holds_nobody_for_long(monkeypatch):
    from letta.server.rest_api import streaming_response

    monkeypatch.setattr(streaming_response, "_SECONDS_TO_CLOSE", 0.2)
    is_closed = asyncio.Event()

    async def _the_stream():
        try:
            yield "a piece"
            await asyncio.sleep(60)
        finally:
            while not is_closed.is_set():
                try:
                    await is_closed.wait()
                except asyncio.CancelledError:
                    pass

    a_stream = streaming_response.add_keepalive_to_stream(_the_stream(), "a-run", keepalive_interval=30)
    assert await anext(a_stream) == "a piece"
    await asyncio.sleep(0.01)
    the_start = asyncio.get_running_loop().time()
    await a_stream.aclose()
    assert 0.15 < asyncio.get_running_loop().time() - the_start < 1
    is_closed.set()


class _AStream:
    def __init__(self):
        self.is_closed = False

    async def __anext__(self):
        await asyncio.sleep(0)
        return "a piece"

    async def close(self):
        self.is_closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["is stopped", "takes too long"])
async def test_a_stream_ends_although_nobody_reads_on(the_questions, monkeypatch, how):
    """The caller doesn't take the last piece, so nobody asks for the next one."""
    from letta.llm_api.time_limit import TheEnd, TimedStream
    from letta.schemas.llm_config import LLMConfig
    from letta.settings import settings

    monkeypatch.setattr(settings, "local_llm_request_timeout_seconds", 5 if how == "is stopped" else 0.2)
    THE_RUN.set("a-run")
    the_config = LLMConfig(model="m", model_endpoint_type="vllm", model_endpoint="http://127.0.0.1:1/v1", context_window=8192)
    the_stream = _AStream()
    the_timed_one = TimedStream(the_stream, TheEnd(the_config))
    assert await anext(the_timed_one) == "a piece"
    if how == "is stopped":
        the_questions.stopped = {"a-run"}
    await asyncio.sleep(0.3)
    assert the_stream.is_closed, "the model goes on writing"
    with pytest.raises(LLMTimeoutError) as the_error:
        await anext(the_timed_one)
    assert isinstance(the_error.value, LLMRequestStoppedError) == (how == "is stopped")
