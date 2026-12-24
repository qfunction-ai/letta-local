"""Bounded tool output: cap each captured stream (stdout/stderr) so a
runaway tool cannot buffer unboundedly in the server's memory. The
moment either stream passes the cap the tool process is killed (a
blocked tool cannot otherwise release its other pipe) and the other
reader drains to EOF; a clear error naming the limit is raised."""

import asyncio
import logging

logger = logging.getLogger(__name__)

DEFAULT_MAX_STREAM_BYTES = 1 * 1024 * 1024  # 1 MiB per stream


async def _read_capped_stream(stream, cap_bytes: int):
    """Read one stream up to cap_bytes; return (data, exceeded)."""
    chunks = []
    total = 0
    exceeded = False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        if total + len(chunk) > cap_bytes:
            chunks.append(chunk[: cap_bytes - total])
            total = cap_bytes
            exceeded = True
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks), exceeded


async def communicate_capped(process, cap_bytes: int = DEFAULT_MAX_STREAM_BYTES):
    """Like process.communicate() but each stream is capped. The moment
    either reader passes the cap the process is killed — a tool blocked
    writing into a full pipe never closes its other pipe, so waiting for
    both readers first would deadlock — and the surviving reader drains
    to EOF. Returns (stdout_bytes, stderr_bytes); raises a clear error
    if either stream was capped."""
    stdout_task = asyncio.ensure_future(_read_capped_stream(process.stdout, cap_bytes))
    stderr_task = asyncio.ensure_future(_read_capped_stream(process.stderr, cap_bytes))

    exceeded = False
    pending = {stdout_task, stderr_task}
    while pending:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        if any(task.result()[1] for task in done):
            exceeded = True
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            break

    if exceeded:
        # the killed child releases both pipes: drain the survivor to EOF
        await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        await process.wait()
        raise RuntimeError(
            f"Tool output exceeded the {cap_bytes} byte per-stream capture limit; the tool was terminated."
        )

    # both pipes are at EOF, but the tool may still be alive (a child that
    # closed its output and kept running): await its exit like
    # communicate() did, so the caller's timeout covers the whole life of
    # the tool and process.returncode is set when this returns.
    await process.wait()
    stdout_bytes, _ = stdout_task.result()
    stderr_bytes, _ = stderr_task.result()
    return stdout_bytes, stderr_bytes
