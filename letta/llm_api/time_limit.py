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

import httpx
import openai

from letta.errors import LLMTimeoutError
from letta.schemas.llm_config import LLMConfig

THE_CALLERS_SECONDS: ContextVar[Optional[float]] = ContextVar("the_callers_seconds", default=None)
# a point in time of `time.monotonic()`, so what is left gets less by itself
THE_END_OF_THE_RUN: ContextVar[Optional[float]] = ContextVar("the_end_of_the_run", default=None)

THE_TRIES = 3
_THE_LONGEST_PAUSE = 8.0


class TheEnd:
    """The end of one request: made when it's sent, and used until its last piece."""

    def __init__(self, llm_config: LLMConfig):
        from letta.settings import settings

        self.is_the_runs = False
        self.at: Optional[float] = None
        if not llm_config.is_local_inference_endpoint:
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
            return LLMTimeoutError("The run reached its time limit during a request to the model.", details={"is_the_runs_limit": True})
        return LLMTimeoutError(f"The request to the model took longer than {self.seconds:g} seconds and was closed.")

    async def wait_for(self, an_awaitable):
        """Its result, or our error at the end. Someone else's timeout stays what it is."""
        if self.at is None:
            return await an_awaitable
        try:
            async with asyncio.timeout(self.left()) as the_scope:
                return await an_awaitable
        except TimeoutError:
            if the_scope.expired():
                raise self.error() from None
            raise

    def pause_before(self, the_error: Exception, a_try: int) -> float:
        """The server's `Retry-After`, or half a second and then one. The end of the request comes first."""
        the_headers = getattr(getattr(the_error, "response", None), "headers", {})
        try:
            the_pause = float(the_headers.get("retry-after"))
        except (TypeError, ValueError):
            the_pause = 0.5 * 2**a_try
        return min(max(0.0, the_pause), _THE_LONGEST_PAUSE, self.left() or 0.0)


def is_the_runs_limit(an_error: BaseException) -> bool:
    return isinstance(an_error, LLMTimeoutError) and bool((an_error.details or {}).get("is_the_runs_limit"))


def can_be_sent_again(an_error: Exception) -> bool:
    """Only what the model can't have worked on: a connection that never opened, a 429, a 502 and a 503."""
    if isinstance(an_error, openai.APIConnectionError):
        return isinstance(an_error.__cause__, (httpx.ConnectError, httpx.ConnectTimeout))
    return isinstance(an_error, openai.APIStatusError) and an_error.status_code in (429, 502, 503)


class TimedStream:
    """The library's stream. Only the wait for a piece is timed: what the reader does between two pieces isn't cut off."""

    def __init__(self, the_stream, the_end: TheEnd):
        self._the_stream, self._the_end = the_stream, the_end

    def __getattr__(self, a_name):
        return getattr(self._the_stream, a_name)

    async def __aenter__(self):
        await self._the_stream.__aenter__()
        return self

    async def __aexit__(self, *the_error):
        return await self._the_stream.__aexit__(*the_error)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self._the_end.wait_for(self._the_stream.__anext__())
        except LLMTimeoutError:
            await self._the_stream.close()
            raise
