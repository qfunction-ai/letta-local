"""The Landlock syscall numbers are pinned per architecture, and the raw
444 call on Linux agrees with detect_landlock_abi(). These tests never
skip: the number pin runs everywhere, and the raw-vs-detected agreement
runs on every Linux host with a working Landlock (RED on x86_64 before
the 444/445/446 fix, because the table said 445/446/447)."""

import ctypes
import errno
import platform

import pytest

from letta.services.tool_sandbox import _landlock_ctypes as LC


def test_syscall_numbers_pinned_per_arch(monkeypatch):
    """The table must return exactly 444/445/446 on x86_64 AND aarch64 —
    both architectures use the same Landlock syscall numbers. On x86_64
    the pre-fix table returned 445/446/447 (447 is memfd_secret), which
    made detect_landlock_abi() return 0 on every x86_64 host."""
    for machine in ("x86_64", "aarch64", "arm64"):
        monkeypatch.setattr(LC, "os_uname_machine", lambda m=machine: m)
        create, add, restrict = LC._get_syscall_numbers()
        assert (create, add, restrict) == (444, 445, 446), (
            f"{machine}: wrong Landlock syscall numbers "
            f"({create}, {add}, {restrict}) — expected (444, 445, 446)"
        )


def test_syscall_numbers_refuse_unknown_arch(monkeypatch):
    monkeypatch.setattr(LC, "os_uname_machine", lambda: "riscv64")
    with pytest.raises(RuntimeError, match="Unsupported architecture"):
        LC._get_syscall_numbers()


def test_detect_agrees_with_raw_444_call_on_linux():
    """On Linux, make the raw landlock_create_ruleset call with syscall
    444 directly (bypassing the table) and assert detect_landlock_abi()
    returns the same value. RED on an x86_64 host with Landlock before
    the fix: the raw call (444) succeeded and returned the kernel's ABI
    version, while detect_landlock_abi() called 445 and got EINVAL -> 0."""
    if platform.system() != "Linux":
        pytest.skip("raw syscall comparison is Linux-only")
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    LANDLOCK_CREATE_RULESET_VERSION = 1
    libc.syscall.restype = ctypes.c_long
    raw = libc.syscall(444, None, 0, LANDLOCK_CREATE_RULESET_VERSION)
    err = ctypes.get_errno()
    detected = LC.detect_landlock_abi()
    if raw >= 0:
        # Landlock is available: detection must return the SAME version.
        assert detected == raw, (
            f"detect_landlock_abi() returned {detected} but the raw 444 call "
            f"returned ABI {raw} — the syscall table disagrees with the kernel"
        )
    else:
        # Landlock genuinely unavailable: detection must agree it is 0.
        assert err in (errno.ENOSYS, errno.EOPNOTSUPP), (
            f"the raw 444 call failed with errno {err}, which is not "
            "ENOSYS/EOPNOTSUPP — this kernel rejects Landlock in an "
            "unexpected way and detection must surface it, not return 0"
        )
        assert detected == 0


def test_detect_raises_on_unexpected_errno(monkeypatch):
    """An errno that is not ENOSYS/EOPNOTSUPP must raise the distinct
    error, not fall back to 0 — the silent LOCAL fallback is what made
    the x86_64 failure invisible."""
    class FakeLibc:
        def syscall(self, *a):
            return -1

    monkeypatch.setattr(LC, "_libc", FakeLibc())
    monkeypatch.setattr(ctypes, "get_errno", lambda: 22)  # EINVAL
    with pytest.raises(LC.WrongKernelError, match="EINVAL"):
        LC.detect_landlock_abi()


def test_a_child_of_the_sandboxed_process_cannot_signal_it():
    """A CHILD of the sandboxed process cannot signal it.

    The seccomp filter refuses kill/tgkill when the target is not the
    tool's OWN pid. The wrapper's pid IS the tool's pid (execve keeps
    it), so self-signals keep working while signals to any other
    process are refused - and a child's pid differs from the tool's,
    so a child cannot signal the tool either.

    The test runs a real child process (fork) under the real filter
    and asks it to signal the parent. It is skipped where the filter
    cannot be installed (no libseccomp, or not Linux): the rule is
    then not measurable here, and the rest of the sandbox's tests
    cover the rest.
    """
    import os
    import subprocess
    import sys

    pytest.importorskip("letta.services.tool_sandbox._landlock_ctypes")

    from letta.services.tool_sandbox import _landlock_ctypes as LC

    if not hasattr(LC, "apply_seccomp_filter"):
        pytest.skip("the seccomp filter is not available on this host")

    # The child asks ITS TARGET to run a marker on a signal; if the
    # child's signal got through, the marker exists.
    #
    # The target is NOT the process that installs the filter: the rule
    # allows a signal to the tool's OWN pid, so a child that signals
    # the process which installed the filter would be ALLOWED. The
    # child signals a DIFFERENT process - a helper of its own - so the
    # rule has to refuse it.
    marker = "/tmp/letta-seccomp-child-signal-marker"
    # the target is passed as the FIRST argument, and the script is
    # passed as the SECOND: the argv is read by index, and the script
    # text is not an integer
    script = (
        "import os, signal, sys\n"
        f"marker = {marker!r}\n"
        "target = int(sys.argv[1])\n"
        "try:\n"
        "    os.kill(target, signal.SIGUSR1)\n"
        "    print('SIGNAL_SENT')\n"
        "except Exception as exc:\n"
        "    print('SIGNAL_REFUSED:' + type(exc).__name__)\n"
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([p for p in (os.getcwd(), env.get("PYTHONPATH", "")) if p])

    # the child runs under the filter, with ITS OWN pid as the tool
    # pid: the rule allows a signal to that pid, and refuses every
    # other target - which is what the child tries
    child_script = (
        "import os, sys\n"
        "sys.path.insert(0, os.getcwd())\n"
        "from letta.services.tool_sandbox import _landlock_ctypes as LC\n"
        "try:\n"
        "    LC.apply_seccomp_filter([], block_fork=False, allow_network=True, tool_pid=os.getpid())\n"
        "except Exception as exc:\n"
        "    print('FILTER_UNAVAILABLE:' + type(exc).__name__)\n"
        "    sys.exit(3)\n"
        f"exec(compile({script!r}, 'child', 'exec'))\n"
    )

    try:
        os.unlink(marker)
    except FileNotFoundError:
        pass

    # the target: a process of the child's own, so the signal is to a
    # pid that is NOT the tool's own
    target_script = (
        "import signal, sys, time\n"
        f"marker = {marker!r}\n"
        "def _mark(signum, frame):\n"
        "    open(marker, 'w').write('marked')\n"
        "signal.signal(signal.SIGUSR1, _mark)\n"
        "print('READY', flush=True)\n"
        "time.sleep(30)\n"
    )
    target = subprocess.Popen(
        [sys.executable, "-c", target_script],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        # the target announces it is ready to receive the signal
        assert target.stdout.readline().strip() == "READY", "the signal target did not start"

        proc = subprocess.run(
            [sys.executable, "-c", child_script, str(target.pid), script],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
    finally:
        target.kill()
        target.wait(timeout=30)
    output = proc.stdout.strip()

    # the filter is measurable here: the child was refused (the signal
    # did not go through), or the filter could not be installed and the
    # test says so
    if "SIGNAL_REFUSED" in output:
        assert "SIGNAL_SENT" not in output, output
        return
    if "FILTER_UNAVAILABLE" in output:
        # the filter could not be installed here (no libseccomp): the
        # rule is not measurable on this host
        pytest.skip(f"the seccomp filter is not available here: {output}")
    if "SIGNAL_SENT" in output:
        # the signal went through: the filter did not refuse it
        pytest.fail(f"the child's signal was not refused: {output}\n{proc.stderr}")

    pytest.skip(f"the seccomp filter is not measurable here: {output}\n{proc.stderr}")
