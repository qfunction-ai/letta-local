"""The capped reader must not wait for ever for a tool that is dead.

RED on the pre-fix tree by assertion: the capped call hung until the
test's own timeout, because the reader that passed the cap stopped
reading, so its pipe stayed open, and asyncio only reports a
subprocess's exit once every pipe is closed.
"""

import asyncio
import sys
import time

import pytest

# The tool closes stderr, writes past the cap into stdout, and sleeps.
# The pipe of stdout is then certainly full when the tool is killed.
THE_TOOL = (
    "import os, sys, time\n"
    "os.close(2)\n"
    "sys.stdout.write('x' * (1024 * 1024 + 400000))\n"
    "sys.stdout.flush()\n"
    "time.sleep(60)\n"
)


def _kill_later(process, delay=0.2):
    """A kill that happens AFTER the wait for the exit: so the wait
    always comes first, and the hang is the one the fix has to cure.

    The call returns at once and the real kill is scheduled, so the
    caller reaches its wait for the exit while the tool is still
    alive."""
    real_kill = process.kill
    process.kill = lambda: asyncio.get_running_loop().call_later(delay, real_kill)


class TestCappedOutputDoesNotHang:
    def test_a_tool_that_writes_past_the_cap_and_sleeps_is_killed_and_the_call_ends(self):
        """The capped call ENDS: the tool is dead and the cap error is
        raised, instead of the call waiting for the tool's exit for
        ever.

        The kill is delayed so that the wait for the exit always comes
        first - that is the order in which the hang happens."""

        async def _run():
            from letta.services.tool_sandbox.output_limits import communicate_capped

            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                THE_TOOL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _kill_later(proc)
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="capture limit"):
                await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=30)
            elapsed = time.monotonic() - started
            assert proc.returncode is not None, "the tool was not killed"
            assert elapsed < 10, f"the capped call took {elapsed:.1f}s; it waited for the dead tool"

        asyncio.run(_run())

    def test_a_child_of_the_tool_does_not_hold_the_call(self):
        """A tool that starts a child of its own: the child holds the
        pipe open after the tool is dead. The call still ends within a
        few seconds, and the child is left alone."""

        async def _run():
            from letta.services.tool_sandbox.output_limits import communicate_capped

            tool = (
                "import os, subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "sys.stdout.write('x' * (1024 * 1024 + 400000))\n"
                "sys.stdout.flush()\n"
                "time.sleep(60)\n"
            )
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                tool,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="capture limit"):
                await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=30)
            elapsed = time.monotonic() - started
            assert proc.returncode is not None, "the tool was not killed"
            assert elapsed < 10, f"the capped call took {elapsed:.1f}s; it waited for the tool's child"

        asyncio.run(_run())

    def test_the_timeout_path_also_ends_when_the_pipes_are_full(self):
        """The caller's own timeout, with the pipes full: the path ends
        and the tool is dead afterwards.

        Two shapes are covered: the caller's wait_for fires (the tool
        is then terminated and killed by the caller), and the cap is
        reached first (the call ends with the cap error). Either way
        the call ends and the tool does not live on."""
        from letta.services.tool_sandbox.output_limits import communicate_capped

        async def _run():
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                THE_TOOL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _kill_later(proc)
            started = time.monotonic()
            try:
                await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=0.5)
            except (asyncio.TimeoutError, RuntimeError):
                pass
            elapsed = time.monotonic() - started
            # the caller gives up: the tool is terminated, then killed
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            assert proc.returncode is not None, "the tool was not killed"
            assert elapsed < 10, f"the timeout path took {elapsed:.1f}s"

        asyncio.run(_run())

    def test_the_output_under_the_cap_is_still_returned(self):
        """A tool whose output is under the cap: the bytes come back, as
        bytes."""

        async def _run():
            from letta.services.tool_sandbox.output_limits import communicate_capped

            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "import sys; sys.stdout.write('hello'); sys.stderr.write('there')",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=30)
            assert out == b"hello"
            assert err == b"there"

        asyncio.run(_run())


class TestTheCapIsALimitOnWhatIsKept:
    """The cap is a limit on the bytes KEPT: an output of exactly the
    cap is not capped, and an output one byte past it is."""

    CAP = 4096

    async def _run(self, stream, size):
        from letta.services.tool_sandbox.output_limits import communicate_capped

        writer = (
            "import sys\n"
            "sys.stdout.buffer.write(b'x' * %d)\n"
            "sys.stdout.buffer.flush()\n" % size
            if stream == "stdout"
            else "import sys\n"
            "sys.stderr.buffer.write(b'x' * %d)\n"
            "sys.stderr.buffer.flush()\n" % size
        )
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            writer,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        return await asyncio.wait_for(communicate_capped(proc, cap_bytes=self.CAP), timeout=30)

    def test_stdout_of_exactly_the_cap_is_returned(self):
        """stdout with exactly the cap's bytes: the bytes come back and
        no cap error is raised."""

        async def _run():
            out, err = await self._run("stdout", self.CAP)
            assert len(out) == self.CAP
            assert err == b""

        asyncio.run(_run())

    def test_stderr_of_exactly_the_cap_is_returned(self):
        """stderr with exactly the cap's bytes: the bytes come back and
        no cap error is raised."""

        async def _run():
            out, err = await self._run("stderr", self.CAP)
            assert len(err) == self.CAP
            assert out == b""

        asyncio.run(_run())

    def test_stdout_one_byte_past_the_cap_raises_the_cap_error(self):
        """stdout one byte past the cap: a byte is dropped, so the cap
        error is raised."""

        async def _run():
            with pytest.raises(RuntimeError, match="capture limit"):
                await self._run("stdout", self.CAP + 1)

        asyncio.run(_run())

    def test_stderr_one_byte_past_the_cap_raises_the_cap_error(self):
        """stderr one byte past the cap: a byte is dropped, so the cap
        error is raised."""

        async def _run():
            with pytest.raises(RuntimeError, match="capture limit"):
                await self._run("stderr", self.CAP + 1)

        asyncio.run(_run())


class TestACancelLeavesNothingBehind:
    """When the caller gives up, our own tasks must go too: a child of
    the tool holds the pipes open, and the caller must not wait for the
    child's whole life to see the tool's exit."""

    def test_a_cancel_cancels_our_tasks_and_the_exit_is_seen(self):
        """The caller gives up after a second while a child of the tool
        holds the pipes: afterwards none of our tasks is left, and
        after terminate() the exit is seen within a second."""

        async def _run():
            from letta.services.tool_sandbox.output_limits import communicate_capped

            tool = (
                "import subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "sys.stdout.write('a little')\n"
                "sys.stdout.flush()\n"
                "time.sleep(60)\n"
            )
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                tool,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            before = len(asyncio.all_tasks())
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=1)
            # our own tasks must be gone
            await asyncio.sleep(0.2)
            after = len(asyncio.all_tasks())
            assert after <= before, f"tasks were left behind: {before} before, {after} after"

            # the exit is seen promptly
            started = time.monotonic()
            proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=5)
            elapsed = time.monotonic() - started
            assert elapsed < 1.0, f"the exit took {elapsed:.1f}s after terminate()"

        asyncio.run(_run())

    def test_a_cancel_that_arrives_during_the_cleanup_is_not_lost(self):
        """A cancel that arrives while the call is cleaning up must not
        be swallowed: a call that was cancelled before it finished must
        never return its bytes as if nothing had stopped it.

        The tool's output ends (so the readers reach EOF and the call
        moves on to the wait for the tool's exit), and the wait
        schedules the cancel a few loop steps later, so it lands around
        the cleanup. Every number of steps is tried, because the
        landing point moves with the loop.

        A cancel that lands on a call that has ALREADY finished is a
        no-op, and returning the bytes is then right. So the test asks
        the cancel itself: `task.cancel()` returns True only when the
        task was still running, and only then must the call not have
        returned bytes."""
        from letta.services.tool_sandbox.output_limits import communicate_capped

        async def _one(steps):
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "import sys; sys.stdout.write('hello'); sys.stdout.flush()",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            loop = asyncio.get_running_loop()
            real_wait = proc.wait
            holder = {}

            def _chain(n, fn):
                if n <= 0:
                    fn()
                    return
                loop.call_soon(_chain, n - 1, fn)

            def _cancel_the_call():
                # True only when the call was still running
                holder["cancelled"] = holder["task"].cancel()

            def _wait_that_cancels():
                _chain(steps, _cancel_the_call)
                return real_wait()

            proc.wait = _wait_that_cancels
            task = asyncio.ensure_future(communicate_capped(proc, cap_bytes=1024 * 1024))
            holder["task"] = task
            returned_bytes = False
            try:
                await task
                returned_bytes = True
            except asyncio.CancelledError:
                returned_bytes = False
            finally:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        await proc.wait()
                    except Exception:
                        pass
            return returned_bytes, holder.get("cancelled", False)

        async def _run():
            for steps in range(1, 13):
                returned, cancelled = await _one(steps)
                if cancelled:
                    # the cancel reached a running call: it must not
                    # have returned its bytes
                    assert not returned, f"with {steps} steps the cancelled call returned its bytes"

        asyncio.run(_run())

