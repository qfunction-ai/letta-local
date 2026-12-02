"""Time-bounded regular expressions for the file tools (v0.16.42 S-17).

`grep_files` takes a pattern from the model, and so from anything the model has read. The standard `re` engine
can backtrack for minutes on a pattern such as `(a+)+$`, and it cannot be interrupted: the search ran inside a
coroutine, so `asyncio.wait_for` could not stop it, and one pattern blocked the server's event loop for every
user. The `regex` package (already a dependency) takes a per-call timeout. Every search here gets the smaller of
a per-call cap and what is left of the operation's overall deadline; running out raises `RegexTimeout`, a
`ValueError`, so the tool returns an error to the model and the server keeps serving.

F4 (independent review): the grep loops yielded every 500 lines, so a pattern that took just under the per-call
cap on each line held the event loop for the whole operation budget. The loops now call `Deadline.pace()`
before each search, which yields once the operation has held the loop for YIELD_EVERY_SECONDS. The event loop
is then held for at most about one per-call cap plus that interval at a time.
"""

import asyncio
import time

import regex

# A single search call never blocks the event loop for longer than this.
CALL_TIMEOUT_SECONDS = 0.2
# The grep loops yield to the event loop at least this often (Deadline.pace).
YIELD_EVERY_SECONDS = 0.02


class RegexTimeout(ValueError):
    """A search exceeded its time budget."""


def compile_guarded(pattern: str, *, ignore_case: bool = True, multiline: bool = True):
    """Compile with the `regex` engine in its `re`-compatible mode (VERSION0)."""
    flags = regex.VERSION0
    if ignore_case:
        flags |= regex.IGNORECASE
    if multiline:
        flags |= regex.MULTILINE
    try:
        return regex.compile(pattern, flags)
    except regex.error as e:
        raise ValueError(f"Invalid regex pattern: {e}") from e


class Deadline:
    """An overall time budget shared by every search of one operation."""

    def __init__(self, seconds: float, call_timeout: float = CALL_TIMEOUT_SECONDS):
        self._end = time.monotonic() + seconds
        self._call_timeout = call_timeout
        self._last_yield = time.monotonic()

    async def pace(self):
        """Yield to the event loop when this operation has held it for YIELD_EVERY_SECONDS. Call before each search."""
        if time.monotonic() - self._last_yield >= YIELD_EVERY_SECONDS:
            await asyncio.sleep(0)
            self._last_yield = time.monotonic()

    def search(self, compiled, text: str):
        remaining = self._end - time.monotonic()
        if remaining <= 0:
            raise RegexTimeout("Search stopped: the time limit for this search was reached. Narrow the pattern or the files.")
        try:
            return compiled.search(text, timeout=min(remaining, self._call_timeout))
        except TimeoutError as e:
            raise RegexTimeout(
                "Search stopped: the pattern took too long to match (it may backtrack catastrophically). Simplify it."
            ) from e
