"""A stop of a run ends the request to the model that the run waits for.

Nobody else would: while the model is silent, no loop asks whether the run still goes on. So each
open request is known here. A stop in the same worker ends it at once. For a stop in another one, and
for an app that was revoked, one task per worker asks the database once a second, about all of them together.
With no open request, it asks nothing.
"""

import asyncio
import contextvars
from typing import Callable, Optional, Set
from weakref import WeakKeyDictionary, WeakSet

from letta.errors import LLMRequestStoppedError
from letta.log import describe_error, get_logger

logger = get_logger(__name__)

THE_RUN: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("the_run", default=None)

_SECONDS_BETWEEN_TWO_QUESTIONS = 1.0

_the_open_ones: "WeakSet[Stoppable]" = WeakSet()
_the_watchers: "WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Task]" = WeakKeyDictionary()


class Stoppable:
    """Something that a run waits for. It's known until it's closed, or nobody has it any more."""

    def __init__(self):
        self.run_id = THE_RUN.get()
        self.is_stopped = False
        self._scope: Optional[asyncio.Timeout] = None
        self.when_stopped: Optional[Callable[[], None]] = None
        if self.run_id is None:
            return
        self._loop = asyncio.get_running_loop()
        _the_open_ones.add(self)
        a_watcher = _the_watchers.get(self._loop)
        if a_watcher is None or a_watcher.done():
            # a context of its own: it isn't a part of this run
            _the_watchers[self._loop] = self._loop.create_task(_watch(self._loop), context=contextvars.Context())

    def close(self) -> None:
        _the_open_ones.discard(self)

    def left(self) -> Optional[float]:
        return None

    def error(self) -> Exception:
        return TimeoutError()

    async def wait_for(self, a_coroutine):
        """Its result. If the run is stopped or the time is over, it's cancelled, and that's the error."""
        if self.is_stopped:
            a_coroutine.close()  # it never starts
            raise LLMRequestStoppedError()
        try:
            async with asyncio.timeout(self.left()) as self._scope:
                return await a_coroutine
        except TimeoutError:
            if self.is_stopped:
                raise LLMRequestStoppedError() from None
            if self._scope.expired():
                raise self.error() from None
            raise  # someone else's timeout stays what it is

    def stop(self) -> None:
        self.is_stopped = True
        if self._scope is not None:
            try:
                self._scope.reschedule(self._loop.time())
            except RuntimeError:
                pass  # it has just ended; the next wait sees the stop
        if self.when_stopped is not None:
            self.when_stopped()


def stop_the_requests_of(run_id: str) -> None:
    for a_request in [a_request for a_request in _the_open_ones if a_request.run_id == run_id]:
        a_request._loop.call_soon_threadsafe(a_request.stop)


async def _watch(the_loop) -> None:
    while await _one_is_open_after_a_question(the_loop):
        await asyncio.sleep(_SECONDS_BETWEEN_TWO_QUESTIONS)


async def _one_is_open_after_a_question(the_loop) -> bool:
    """A function of its own: between two questions, the watcher must not keep a request alive."""
    the_open_ones = [a_request for a_request in _the_open_ones if a_request._loop is the_loop]
    if not the_open_ones:
        return False
    try:
        the_stopped = await _the_stopped_of({a_request.run_id for a_request in the_open_ones})
    except Exception as e:
        # nobody knows, so nothing is stopped
        logger.warning(f"Couldn't ask whether runs were stopped: {describe_error(e)}")
        return True
    for a_request in the_open_ones:
        if a_request.run_id in the_stopped:
            a_request.stop()
    return True


async def _the_stopped_of(the_runs: Set[str]) -> Set[str]:
    """Cancelled, deleted, or started by an app that may not work here any more. At most two statements."""
    from sqlalchemy import select

    from letta.orm.app_principals import AppOrganization, AppPrincipal
    from letta.orm.run import Run
    from letta.schemas.enums import RunStatus
    from letta.security.principal_resume import APP_PREFIX
    from letta.server.db import db_registry

    async with db_registry.async_session() as session:
        the_rows = (
            await session.execute(
                select(Run.id, Run.status, Run.principal_id, Run.organization_id).where(Run.id.in_(the_runs), Run.is_deleted.is_(False))
            )
        ).all()
        the_apps = {a_row.principal_id.removeprefix(APP_PREFIX) for a_row in the_rows if (a_row.principal_id or "").startswith(APP_PREFIX)}
        the_allowed = set()
        if the_apps:
            the_allowed = {
                tuple(a_row)
                for a_row in await session.execute(
                    select(AppPrincipal.id, AppOrganization.organization_id)
                    .join(AppOrganization, AppOrganization.app_id == AppPrincipal.id)
                    .where(AppPrincipal.id.in_(the_apps), AppPrincipal.status == "active")
                )
            }
    the_going_on = {
        a_row.id
        for a_row in the_rows
        if a_row.status != RunStatus.cancelled
        and (
            not (a_row.principal_id or "").startswith(APP_PREFIX)
            or (a_row.principal_id.removeprefix(APP_PREFIX), a_row.organization_id) in the_allowed
        )
    }
    return the_runs - the_going_on
