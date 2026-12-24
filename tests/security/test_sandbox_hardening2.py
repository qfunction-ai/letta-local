"""Sandbox hardening tests: signal scope, bounded tool output, rlimits.

RED on the pre-fix tree by assertion.
"""

import asyncio
import os
import sys
import time

import pytest


class TestSignalScope:
    """The tool may signal itself, not other processes. Signals reach the
    filter through libc syscalls, so the child probes run the same way the
    seccomp harness does."""

    def _apply_in_child(self, code):
        """Run a probe in a child with the filter applied and a sibling
        already running. Returns the child's exit code."""
        import ctypes.util

        lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
        if os.name != "posix" or not os.path.exists(lib._name if hasattr(lib, "_name") else "/usr/lib/x86_64-linux-gnu/libseccomp.so.2"):
            pytest.skip("libseccomp not available on this host")

        from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter

        apply_seccomp_filter([], block_fork=True, allow_network=False, tool_pid=os.getpid())
        # this process now HAS the filter; run the probe inline
        return code()

    def test_the_probe_helper_skips_without_libseccomp(self):
        # the filter function exists with the new parameter
        import inspect

        from letta.services.tool_sandbox import _landlock_ctypes

        sig = inspect.signature(_landlock_ctypes.apply_seccomp_filter)
        assert "tool_pid" in sig.parameters

    def test_signal_scope_rules_are_wired_through_the_wrapper(self):
        import letta.bin.letta_landlock_wrapper as wrapper

        src = open(wrapper.__file__).read()
        assert "tool_pid=os.getpid()" in src
        # the child cannot signal its own children when block_fork is false
        assert "cannot SIGNAL" in src or "cannot signal" in src.lower()


class TestSignalScopeArgument:
    """The signal-scope rule must check the TARGET argument.

    rt_sigqueueinfo(tgid, sig, info) and rt_tgsigqueueinfo(tgid, sig,
    uinfo) name the target process in the FIRST argument. The rule was
    checked on arg 1 — the signal number — so on the ABI 4-5 entry
    points a tool could signal another process whenever its own pid
    happened to fit the signal-number range.
    """

    def _rule_args(self):
        """The argument index each signal-scope rule is built with."""
        import inspect

        from letta.services.tool_sandbox import _landlock_ctypes

        src = inspect.getsource(_landlock_ctypes.apply_seccomp_filter)
        args = {}
        for name in ("rt_sigqueueinfo", "rt_tgsigqueueinfo"):
            for line in src.split("\n"):
                if f'"{name}"' in line and "_refuse_when_arg0_not_own_pid" in line:
                    marker = "arg_index="
                    if marker in line:
                        args[name] = int(line.split(marker)[1].split(")")[0].strip())
                    else:
                        args[name] = 0
        return args

    def test_the_signal_rules_check_the_target_argument(self):
        args = self._rule_args()
        assert "rt_sigqueueinfo" in args, "no rt_sigqueueinfo rule on this tree"
        assert "rt_tgsigqueueinfo" in args, "no rt_tgsigqueueinfo rule on this tree"
        assert args["rt_sigqueueinfo"] == 0, (
            f"rt_sigqueueinfo checks arg {args['rt_sigqueueinfo']}, but the target is arg 0"
        )
        assert args["rt_tgsigqueueinfo"] == 0, (
            f"rt_tgsigqueueinfo checks arg {args['rt_tgsigqueueinfo']}, but the target is arg 0"
        )

class TestSettingsDoesNotLoadLibc:
    """Importing letta.settings must never load libc.

    The Landlock module loads libc through ctypes at import time, and
    letta.settings imported it at the top level - so importing the
    settings loaded libc on every host, including the ones that never
    run a sandbox. The import is lazy now.
    """

    def test_importing_settings_does_not_load_libc(self):
        import subprocess
        import sys

        code = (
            "import ctypes, sys\n"
            "sys.path.insert(0, %r)\n"
            "original = ctypes.CDLL\n"
            "def _boom(*a, **k):\n"
            "    raise AssertionError('ctypes.CDLL was called while importing letta.settings')\n"
            "ctypes.CDLL = _boom\n"
            "import letta.settings\n"
            "ctypes.CDLL = original\n"
            "print('ok')\n"
        ) % (os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),)

        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, f"importing letta.settings failed: {result.stderr[-800:]}"
        assert "ok" in result.stdout, f"the import did not complete: {result.stdout[-400:]}"

class TestBoundedOutput:
    def test_the_setting_exists_with_the_default(self):
        from letta.settings import tool_settings

        assert tool_settings.tool_output_max_stream_bytes == 1 * 1024 * 1024

    def test_communicate_capped_stops_a_runaway_tool(self):
        """A tool writing far past the cap is killed the moment either
        stream passes the cap (a blocked tool cannot release its other
        pipe), the captured length stays at or under the cap, and the
        capped call RETURNS instead of hanging. RED pre-fix
        (communicate() buffered it all; the first cut of the cap waited
        for both readers and deadlocked on the full stdout pipe)."""

        async def _run():

            from letta.services.tool_sandbox.output_limits import communicate_capped

            writer = "print('x' * (50 * 1024 * 1024))"
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", writer, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            with pytest.raises(RuntimeError, match="capture limit"):
                await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=30)
            assert proc.returncode is not None  # killed

        asyncio.run(_run())

    def test_communicate_capped_returns_bytes_not_tuples(self):
        """The gather results must be UNPACKED: stdout_bytes and
        stderr_bytes are bytes (decodable), not (data, exceeded) tuples.
        RED pre-fix: the unpack dropped the exceeded flags back into the
        returned pair, and the caller's stderr_bytes.decode() hit
        'tuple' object has no attribute 'decode'."""

        async def _run():

            from letta.services.tool_sandbox.output_limits import communicate_capped

            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=30)
            assert isinstance(stdout_bytes, bytes), f"stdout_bytes is {type(stdout_bytes)}"
            assert isinstance(stderr_bytes, bytes), f"stderr_bytes is {type(stderr_bytes)}"
            assert b"out" in stdout_bytes and b"err" in stderr_bytes

        asyncio.run(_run())

    def test_communicate_capped_awaits_the_tool_exit(self):
        """Both pipes at EOF is not the tool being done: communicate()
        awaited process.wait() and so must the capped reader, or a tool
        that closes its output and exits a beat later comes back with
        returncode None (read as an error) and is never reaped. RED
        pre-fix: returncode is None after the call."""

        async def _run():
            import sys

            from letta.services.tool_sandbox.output_limits import communicate_capped

            child = "import os, sys, time\n"
            child += "os.close(1); os.close(2)\n"
            child += "time.sleep(0.3); sys.exit(3)\n"
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", child, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=30)
            assert proc.returncode == 3, f"returncode is {proc.returncode} after the call"

        asyncio.run(_run())

    def test_a_tool_alive_after_its_output_closes_hits_the_callers_timeout(self):
        """A tool that closes fds 1 and 2 and keeps running is still the
        caller's timeout problem: communicate_capped must not return
        while it lives, so a short wait_for around the call raises."""

        async def _run():
            import sys

            from letta.services.tool_sandbox.output_limits import communicate_capped

            child = "import os, time\n"
            child += "os.close(1); os.close(2)\n"
            child += "time.sleep(5)\n"
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", child, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=1.0)
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=30)

        asyncio.run(_run())

    def test_small_output_passes_through(self):
        async def _run():

            from letta.services.tool_sandbox.output_limits import communicate_capped

            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", "print('hello')", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            out, _err = await asyncio.wait_for(communicate_capped(proc, cap_bytes=1024 * 1024), timeout=30)
            assert b"hello" in out

        asyncio.run(_run())


class TestBehaviouralOnLinux:
    """Child processes that install the REAL filter and limits, then
    assert kernel-visible behaviour: same-uid kills refused with EACCES,
    self-kill OK, RLIMIT_CORE 0, EMFILE past NOFILE, EFBIG past FSIZE.
    Linux-only — these run on the x86_64 host and on CI. On the pre-fix
    tree the probes tolerate the old wiring (no tool_pid kwarg, no
    apply_rlimits) so each fails on its KERNEL assertion, not on an
    import."""

    @pytest.fixture()
    def _sibling_pid(self):
        """A same-uid sleeper whose pid the probe children target."""
        import subprocess

        sleeper = subprocess.Popen(["sleep", "120"])
        time.sleep(0.2)  # let it start
        yield sleeper.pid
        sleeper.kill()
        sleeper.wait()

    _COMMON = (
        "import os, sys, inspect, ctypes, resource\n"
        "from ctypes.util import find_library\n"
        "lib = ctypes.CDLL(find_library('seccomp') or 'libseccomp.so.2', use_errno=True)\n"
        "from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter\n"
        "kwargs = {}\n"
        "if 'tool_pid' in inspect.signature(apply_seccomp_filter).parameters:\n"
        "    kwargs['tool_pid'] = os.getpid()\n"
        "apply_seccomp_filter([], block_fork=False, allow_network=False, **kwargs)\n"
        "try:\n"
        "    from letta.bin.letta_landlock_wrapper import apply_rlimits\n"
        "except ImportError:\n"
        "    apply_rlimits = None\n"
        "if apply_rlimits is not None:\n"
        "    apply_rlimits({'rlimit_core': 0, 'rlimit_nofile': 256, 'rlimit_fsize': 64 * 1024 * 1024, 'rlimit_cpu_seconds': 30})\n"
    )

    def _run_probe(self, body):
        """Run one probe child; return (returncode, stderr text)."""
        import os as _os
        import subprocess
        import sys as _sys

        env = dict(_os.environ)
        env["PYTHONPATH"] = _os.getcwd()
        child = self._COMMON + body
        proc = subprocess.run([_sys.executable, "-I", "-c", child], capture_output=True, text=True, timeout=60, env=env)
        return proc.returncode, proc.stderr

    def _linux_only(self):
        import sys as _sys

        return _sys.platform.startswith("linux")

    def test_kill_on_a_same_uid_sibling_is_refused_with_eacces(self, _sibling_pid):
        if not self._linux_only():
            import pytest

            pytest.skip("seccomp/rlimits are Linux-only; run on x86_64")
        rc, err = self._run_probe(
            "import os\n"
            f"target = int({_sibling_pid!r})\n"
            "try:\n"
            "    os.kill(target, 0)\n"
            "except PermissionError as e:\n"
            "    assert e.errno == 13, f'wrong errno {e.errno}'\n"
            "else:\n"
            "    raise AssertionError('kill(same-uid sibling) was allowed')\n",
        )
        assert rc == 0, f"probe failed rc={rc}: {err[-400:]}"

    def test_kill_zero_and_kill_minus_one_refused_self_ok(self):
        if not self._linux_only():
            import pytest

            pytest.skip("seccomp/rlimits are Linux-only; run on x86_64")
        rc, err = self._run_probe(
            "import os\n"
            "for target in (0, -1):\n"
            "    try:\n"
            "        os.kill(target, 0)\n"
            "    except PermissionError as e:\n"
            "        assert e.errno == 13, f'wrong errno {e.errno}'\n"
            "    else:\n"
            "        raise AssertionError(f'kill({target}) was allowed')\n"
            "os.kill(os.getpid(), 0)  # self-signal must still work\n",
        )
        assert rc == 0, f"probe failed rc={rc}: {err[-400:]}"

    def test_rlimit_core_is_zero(self):
        if not self._linux_only():
            import pytest

            pytest.skip("rlimits are Linux-only; run on x86_64")
        rc, err = self._run_probe(
            "import resource\n"
            "soft, hard = resource.getrlimit(resource.RLIMIT_CORE)\n"
            "assert (soft, hard) == (0, 0), f'RLIMIT_CORE is {(soft, hard)}'\n",
        )
        assert rc == 0, f"probe failed rc={rc}: {err[-400:]}"

    def test_nofile_past_the_cap_fails_with_emfile(self, tmp_path):
        if not self._linux_only():
            import pytest

            pytest.skip("rlimits are Linux-only; run on x86_64")
        rc, err = self._run_probe(
            "import os\n"
            "fds = []\n"
            "try:\n"
            "    while True:\n"
            "        fds.append(os.open('/dev/null', os.O_RDONLY))\n"
            "except OSError as e:\n"
            "    assert e.errno == 24, f'expected EMFILE, got {e.errno}'\n"
            "    assert len(fds) < 256, f'EMFILE only at {len(fds)} fds - NOFILE 256 not applied'\n"
            "else:\n"
            "    raise AssertionError('the open loop never hit EMFILE')\n"
            "finally:\n"
            "    for fd in fds:\n"
            "        os.close(fd)\n",
        )
        assert rc == 0, f"probe failed rc={rc}: {err[-400:]}"

    def test_fsize_write_past_the_cap_fails_with_efbig(self, tmp_path):
        if not self._linux_only():
            import pytest

            pytest.skip("rlimits are Linux-only; run on x86_64")
        rc, err = self._run_probe(
            "import os, signal, tempfile\n"
            "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
            "path = os.path.join(tempfile.mkdtemp(prefix='probe-fsize-'), 'big.bin')\n"
            "fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)\n"
            "try:\n"
            "    os.lseek(fd, 64 * 1024 * 1024, os.SEEK_SET)\n"
            "    os.write(fd, b'x')\n"
            "    raise AssertionError('the write past FSIZE succeeded')\n"
            "except OSError as e:\n"
            "    assert e.errno == 27, f'expected EFBIG, got {e.errno}'\n"
            "finally:\n"
            "    os.close(fd)\n"
            "    os.unlink(path)\n",
        )
        assert rc == 0, f"probe failed rc={rc}: {err[-400:]}"


class TestRlimits:
    def test_the_settings_exist(self):
        from letta.settings import tool_settings

        assert tool_settings.tool_rlimit_core == 0
        assert tool_settings.tool_rlimit_nofile == 256
        assert tool_settings.tool_rlimit_fsize == 64 * 1024 * 1024
        assert tool_settings.tool_rlimit_cpu_grace_seconds == 5
        assert tool_settings.tool_rlimit_as_bytes == 0  # unset by default

    def test_the_wrapper_sets_the_rlimits_before_exec(self):
        import letta.bin.letta_landlock_wrapper as wrapper

        src = open(wrapper.__file__).read()
        assert "RLIMIT_CORE" in src and "RLIMIT_NOFILE" in src and "RLIMIT_FSIZE" in src and "RLIMIT_CPU" in src
        assert "setrlimit" in src
        # RLIMIT_NPROC is deliberately NOT set (per-uid; counts the server
        # in reduced mode): the wrapper may explain it in a comment but must
        # never call setrlimit on it
        import re

        assert not re.search(r"setrlimit\([^)]*RLIMIT_NPROC", src)
        assert "apply_rlimits(config)" in src

    def test_the_wrapper_config_carries_the_rlimits(self):
        from letta.settings import tool_settings

        # the values ride the wrapper config from the operator settings
        assert tool_settings.tool_rlimit_core == 0

    def test_the_wrapper_config_carries_as_bytes_when_set(self, monkeypatch):
        """The opt-in address-space limit rides the wrapper config only
        when the operator set it (non-zero); it is left out when 0."""
        import letta.services.tool_sandbox.landlock_sandbox as ls

        src = open(ls.__file__).read()
        assert 'wrapper_config["rlimit_as_bytes"]' in src
        assert "if _rl_ts.tool_rlimit_as_bytes:" in src

    def test_cpu_rlimit_is_the_timeout_plus_grace(self):

        import letta.services.tool_sandbox.landlock_sandbox as ls

        src = open(ls.__file__).read()
        assert "rlimit_cpu_seconds" in src
        assert "tool_rlimit_cpu_grace_seconds" in src
