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

