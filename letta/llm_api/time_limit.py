"""When a request to a local model server has to end.

A request has one point in time at which it ends, whatever it does until then: its tries,
the pauses between them, a field that is left out, and every piece of a stream. The library's
own timeout only measures the time between two pieces.

It's the earliest of three: the operator's limit, the limit the caller named for this request,
and the end of the run. The last two are set by the turn; its tasks inherit them.
Cloud providers keep their own limits and the library's own tries.
"""

import asyncio
import time
from contextvars import ContextVar
from typing import Optional
from urllib.parse import urlsplit

import httpx
import openai

from letta.errors import LLMRequestStoppedError, LLMTimeoutError, in_our_own_words
from letta.llm_api.open_requests import Stoppable
from letta.schemas.llm_config import LLMConfig

THE_CALLERS_SECONDS: ContextVar[Optional[float]] = ContextVar("the_callers_seconds", default=None)
# a point in time of `time.monotonic()`, so what is left gets less by itself
THE_END_OF_THE_RUN: ContextVar[Optional[float]] = ContextVar("the_end_of_the_run", default=None)

THE_TRIES = 3
_THE_LONGEST_PAUSE = 8.0


# They speak OpenAI's language at an address of their own, so they look like a local server.
_THE_CLOUD_PROVIDERS = ("api.mistral.ai", "api.cerebras.ai")


def is_a_local_server(llm_config: LLMConfig) -> bool:
    return llm_config.is_local_inference_endpoint and urlsplit(llm_config.model_endpoint or "").hostname not in _THE_CLOUD_PROVIDERS


class TheEnd(Stoppable):
    """The end of one request: made when it's sent, and used until its last piece."""

    def __init__(self, llm_config: LLMConfig):
        from letta.settings import settings

        super().__init__()
        self.is_the_runs = False
        self.at: Optional[float] = None
        if not is_a_local_server(llm_config):
            return
        self.seconds = min(settings.local_llm_request_timeout_seconds, THE_CALLERS_SECONDS.get() or float("inf"))
        self.at = time.monotonic() + self.seconds
        the_end_of_the_run = THE_END_OF_THE_RUN.get()
        if the_end_of_the_run is not None and the_end_of_the_run <= self.at:
            self.at, self.is_the_runs = the_end_of_the_run, True

    def left(self) -> Optional[float]:
        return None if self.at is None else max(0.0, self.at - time.monotonic())

    def error(self) -> LLMTimeoutError:
        if self.is_the_runs:
            the_text = "The run reached its time limit during a request to the model."
            return in_our_own_words(LLMTimeoutError(the_text, details={"is_the_runs_limit": True}))
        return in_our_own_words(LLMTimeoutError(f"The request to the model took longer than {self.seconds:g} seconds and was closed."))

    def pause_before(self, the_error: Exception, a_try: int) -> float:
        """The server's `Retry-After`, or half a second and then one. The end of the request comes first."""
        the_headers = getattr(getattr(the_error, "response", None), "headers", {})
        try:
            the_pause = float(the_headers.get("retry-after"))
        except (TypeError, ValueError):
            the_pause = 0.5 * 2**a_try
        return max(0.0, min(the_pause, _THE_LONGEST_PAUSE, self.left() or 0.0))


def is_the_runs_limit(an_error: BaseException) -> bool:
    return isinstance(an_error, LLMTimeoutError) and bool((an_error.details or {}).get("is_the_runs_limit"))


def can_be_sent_again(an_error: Exception) -> bool:
    """Only what the model can't have worked on: a connection that never opened, a 429, a 502 and a 503."""
    if isinstance(an_error, openai.APIConnectionError):
        return isinstance(an_error.__cause__, (httpx.ConnectError, httpx.ConnectTimeout))
    return isinstance(an_error, openai.APIStatusError) and an_error.status_code in (429, 502, 503)


class TimedStream:
    """The library's stream. It ends with its request, also if the reader doesn't ask for the next piece.

    A caller that stops reading keeps the reader waiting, and the model would write for nobody.
    """

    def __init__(self, the_stream, the_end: TheEnd):
        self._the_stream, self._the_end = the_stream, the_end
        self._is_waited_for, self._the_closing = False, None
        the_end.when_stopped = self._close_if_nobody_waits
        self._the_timer = None if the_end.at is None else asyncio.get_running_loop().call_later(the_end.left(), self._close_if_nobody_waits)

    def _close_if_nobody_waits(self) -> None:
        if not self._is_waited_for and self._the_closing is None:
            self._the_closing = asyncio.get_running_loop().create_task(self._the_stream.close())

    def __getattr__(self, a_name):
        return getattr(self._the_stream, a_name)

    async def __aenter__(self):
        await self._the_stream.__aenter__()
        return self

    async def __aexit__(self, *the_error):
        self._the_end.close()
        if self._the_timer is not None:
            self._the_timer.cancel()
        return await self._the_stream.__aexit__(*the_error)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._the_closing is not None:
            raise LLMRequestStoppedError() if self._the_end.is_stopped else self._the_end.error()
        self._is_waited_for = True
        try:
            return await self._the_end.wait_for(self._the_stream.__anext__())
        except LLMTimeoutError:
            await self._the_stream.close()
            raise
        finally:
            self._is_waited_for = False
