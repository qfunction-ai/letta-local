"""Bounded tool output: cap each captured stream (stdout/stderr) so a
runaway tool cannot buffer unboundedly in the server's memory. The
moment either stream passes the cap the tool process is killed (a
blocked tool cannot otherwise release its other pipe) and a clear
error naming the limit is raised.

The reader of a capped stream keeps DRAINING the pipe after the cap:
the bytes past the cap are dropped, not kept, so the pipe empties and
closes. Without that, the pipe of the capped stream stays open, and
asyncio only reports a subprocess's exit once every pipe is
disconnected - so the wait for the tool's exit would hang (sometimes:
a tool that writes past the cap and then sleeps hung in about one
case in fifty on one machine, and in every run on another). The drain
has its own time limit: a child of the tool can hold the pipe open
after the tool itself is dead, and the call must not wait for that
child. When the limit is reached the readers are cancelled, the pipes
are closed, and the call ends with the cap error.

An output of exactly the cap is NOT capped: the cap is a limit on
what is kept, so the event is set only when a byte is dropped.
"""

import asyncio
import logging

logger = logging.getLogger(__name__)

DEFAULT_MAX_STREAM_BYTES = 1 * 1024 * 1024  # 1 MiB per stream

# How long the drain after the kill may take before the readers are
# cancelled and the pipes are closed. A child of the tool can hold the
# pipe open; the call ends anyway.
DRAIN_TIMEOUT_SECONDS = 2.0


async def _read_capped_stream(stream, cap_bytes: int, over_cap: asyncio.Event):
    """Read one stream, keeping at most cap_bytes.

    Past the cap the bytes are dropped, but the pipe keeps being read
    to EOF: a pipe that is never drained stays open, and asyncio only
    reports the tool's exit once every pipe is closed. The event is
    set when a byte is DROPPED - an output of exactly the cap is not
    capped - so the caller can kill the tool at once instead of
    waiting for this reader to finish.
    """
    chunks = []
    total = 0
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        room = cap_bytes - total
        if room > 0:
            chunks.append(chunk[:room])
            total += min(len(chunk), room)
        if len(chunk) > room:
            # a byte is dropped: the output is past the cap
            over_cap.set()
    return b"".join(chunks)


def _close_pipes(process) -> None:
    """Close the process's pipes, so a reader that waits on them can
    end."""
    for stream in (process.stdout, process.stderr):
        if stream is None:
            continue
        try:
            stream._transport.close()
        except Exception:
            pass


async def communicate_capped(process, cap_bytes: int = DEFAULT_MAX_STREAM_BYTES):
    """Like process.communicate() but each stream is capped. The moment
    either reader drops a byte past the cap the process is killed — a
    tool blocked writing into a full pipe never closes its other pipe,
    so waiting for both readers first would deadlock — and the readers
    keep draining so the pipes close and the tool's exit is reported.
    Returns (stdout_bytes, stderr_bytes); raises a clear error if
    either stream was capped."""
    over_cap = asyncio.Event()
    stdout_task = asyncio.ensure_future(_read_capped_stream(process.stdout, cap_bytes, over_cap))
    stderr_task = asyncio.ensure_future(_read_capped_stream(process.stderr, cap_bytes, over_cap))
    cap_waiter = asyncio.ensure_future(over_cap.wait())
    readers = asyncio.gather(stdout_task, stderr_task, return_exceptions=True)

    try:
        await asyncio.wait(
            {readers, cap_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )

        if not over_cap.is_set():
            # both pipes are at EOF and the cap was never passed: the
            # tool may still be alive (a child that closed its output
            # and kept running), so await its exit like communicate()
            # did.
            await asyncio.gather(readers, return_exceptions=True)
            await process.wait()
            return stdout_task.result(), stderr_task.result()

        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

        # The readers keep draining the pipes, so the tool's exit is
        # reported. The drain has its own limit: a child of the tool
        # can hold the pipe open after the tool is dead, and the call
        # must not wait for that child.
        try:
            await asyncio.wait_for(asyncio.shield(readers), timeout=DRAIN_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.warning("Tool output drain timed out after %s seconds; closing the pipes", DRAIN_TIMEOUT_SECONDS)
            stdout_task.cancel()
            stderr_task.cancel()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            _close_pipes(process)

        await process.wait()
        raise RuntimeError(
            f"Tool output exceeded the {cap_bytes} byte per-stream capture limit; the tool was terminated."
        )
    finally:
        # On a cancel the caller must not leave our tasks behind: the
        # readers would go on waiting for a pipe that a child of the
        # tool holds open, and the caller would not see the tool's exit
        # for as long as the child lives. The cancel is passed on.
        #
        # The order matters: the pipes are closed BEFORE the wait, so
        # they are closed even if that wait is cancelled. And there is
        # no try around the wait: a cancel that arrives while the
        # cleanup runs must not be swallowed, or a call that had
        # finished normally would return its bytes as if nobody had
        # stopped it.
        for task in (stdout_task, stderr_task, cap_waiter):
            task.cancel()
        _close_pipes(process)
        await asyncio.gather(stdout_task, stderr_task, cap_waiter, return_exceptions=True)
