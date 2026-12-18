"""Seccomp hardening for network-enabled tool sandboxes:
- the network-enabled socket filter becomes an ALLOW-LIST: only plain
  TCP sockets (AF_INET/AF_INET6, masked type == SOCK_STREAM, protocol
  in {0, IPPROTO_TCP}); everything else gets EACCES (MPTCP=262,
  SCTP=132, AF_VSOCK, AF_UNIX, UDP, raw...);
- the mandatory blocked-syscall set grows: unshare/setns, the keyring
  calls (add_key/keyctl/request_key), the SysV IPC calls, the POSIX mq
  calls, bpf/perf_event_open/userfaultfd;
- with block_fork explicitly false, clone is still denied when it
  carries any CLONE_NEW* namespace flag (one masked rule per flag) and
  clone3 returns ENOSYS (its flags sit in a struct seccomp cannot read;
  glibc falls back to clone).

RED on the pre-fix tree by assertion: MPTCP/VSOCK/UDP/non-zero
protocol connected, the new mandatory calls succeeded, and clone with
CLONE_NEWUSER succeeded under block_fork=false.

Harness notes (so a harness error cannot pass as "refused"):
- the syscall number is resolved through libseccomp itself
  (seccomp_syscall_resolve_name) — add_key/keyctl/request_key and
  clone3 have NO glibc wrappers (the keyring calls live in
  libkeyutils), and glibc's clone() wrapper needs a function and a
  stack, so every probe goes through libc.syscall(nr, ...);
- each refusal asserts the SPECIFIC errno (13, or 38 for clone3) and
  asserts the number resolved FIRST (assert nr >= 0);
- a RED run on the old filter can create SysV IPC objects (key 0 =
  IPC_PRIVATE persists), so the IPC probes remove what they create
  before asserting;
- the child is NOT run with -I: it must import the tree's letta.
"""

import platform
import subprocess
import sys

import pytest

# CLONE_NEW* namespace flags (linux/sched.h)
CLONE_NEWUSER = 0x10000000

# enum scmp_compare from seccomp.h — pinned below so a wrong value in
# the module fails everywhere, not only on Linux.
SCMP_CMP_NE = 1
SCMP_CMP_LT = 2
SCMP_CMP_LE = 3
SCMP_CMP_EQ = 4
SCMP_CMP_GE = 5
SCMP_CMP_GT = 6
SCMP_CMP_MASKED_EQ = 7


def _child(code: str) -> None:
    """Run `code` in a child process and assert it exits 0 (the child
    inherits the caller's seccomp/Landlock state; the assertions inside
    `code` check the enforced behaviour). NOT run with -I, so the
    imports resolve to the tree."""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0, f"child failed: {proc.stderr}\n{proc.stdout}"


def _syscall_child(name: str, args: tuple, block_fork: bool, want: int, allow_network: bool, cleanup: str = "") -> None:
    """Probe one syscall under the filter with a harness that resolves
    nr through libseccomp, applies the filter, clears errno, calls
    libc.syscall, then asserts the exact errno."""
    body = (
        "import ctypes, ctypes.util, os\n"
        "from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter\n"
        'lib = ctypes.CDLL(ctypes.util.find_library("seccomp") or "libseccomp.so.2")\n'
        f'nr = lib.seccomp_syscall_resolve_name(b"{name}")\n'
        f'assert nr >= 0, "{name}: did not resolve"\n'
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "libc.syscall.restype = ctypes.c_long\n"
        f"apply_seccomp_filter(blocked_syscalls=[], block_fork={block_fork}, allow_network={allow_network})\n"
        "ctypes.set_errno(0)\n"
        f"ret = libc.syscall(nr, *[ctypes.c_long(a) for a in ({args!r})])\n"
        f'if ret == 0 and "{name}" in ("clone", "clone3"):\n'
        "    os._exit(0)\n"
        + cleanup +
        "err = ctypes.get_errno()\n"
        f'assert ret == -1 and err == {want}, f"{name}: ret={{ret}} errno={{err}}"\n'
    )
    _child(body)


class TestComparatorConstants:
    """The module's comparator values must equal libseccomp's
    enum scmp_compare (NE=1, LT=2, LE=3, EQ=4, GE=5, GT=6,
    MASKED_EQ=7). Wrong values silently invert the filter's meaning
    (GE becomes LE, GT becomes LT) and refuse everything — this pin
    fails on any host, without Linux, so it deliberately sits OUTSIDE
    the Linux-only skip."""

    def test_comparator_constants_match_scmp_compare_enum(self):
        from letta.services.tool_sandbox import _landlock_ctypes as LC

        assert LC._SCMP_CMP_EQ == SCMP_CMP_EQ
        assert LC._SCMP_CMP_GE == SCMP_CMP_GE
        assert LC._SCMP_CMP_GT == SCMP_CMP_GT
        assert LC._SCMP_CMP_MASKED_EQ == SCMP_CMP_MASKED_EQ


@pytest.mark.skipif(platform.system() != "Linux", reason="seccomp is Linux-only")
class TestNetworkAllowList:
    """Network-enabled tools may open only plain TCP sockets."""

    @pytest.fixture(autouse=True)
    def _require_seccomp(self):
        try:
            import ctypes.util

            if ctypes.util.find_library("seccomp") is None and ctypes.util.find_library("libseccomp.so.2") is None:
                pytest.skip("libseccomp not available")
        except Exception:
            pytest.skip("libseccomp not available")

    def test_mptcp_refused(self):
        # AF_INET=2, SOCK_STREAM=1, IPPROTO_MPTCP=262
        _child(
            "import ctypes, ctypes.util\n"
            "from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter\n"
            "apply_seccomp_filter(blocked_syscalls=[], block_fork=True, allow_network=True)\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "fd = libc.socket(2, 1, 262)\n"
            "assert fd == -1 and ctypes.get_errno() == 13, "
            "f'MPTCP socket was allowed: fd={fd} errno={ctypes.get_errno()}'\n"
        )

    def test_vsock_refused(self):
        # AF_VSOCK=40
        _child(
            "import ctypes, ctypes.util\n"
            "from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter\n"
            "apply_seccomp_filter(blocked_syscalls=[], block_fork=True, allow_network=True)\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "fd = libc.socket(40, 1, 0)\n"
            "assert fd == -1 and ctypes.get_errno() == 13, "
            "f'AF_VSOCK socket was allowed: fd={fd} errno={ctypes.get_errno()}'\n"
        )

    def test_udp_refused(self):
        # AF_INET=2, SOCK_DGRAM=2, protocol 0
        _child(
            "import ctypes, ctypes.util\n"
            "from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter\n"
            "apply_seccomp_filter(blocked_syscalls=[], block_fork=True, allow_network=True)\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "fd = libc.socket(2, 2, 0)\n"
            "assert fd == -1 and ctypes.get_errno() == 13, "
            "f'UDP socket was allowed: fd={fd} errno={ctypes.get_errno()}'\n"
        )

    def test_nonzero_protocol_refused(self):
        # AF_INET, SOCK_STREAM, SCTP=132
        _child(
            "import ctypes, ctypes.util\n"
            "from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter\n"
            "apply_seccomp_filter(blocked_syscalls=[], block_fork=True, allow_network=True)\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "fd = libc.socket(2, 1, 132)\n"
            "assert fd == -1 and ctypes.get_errno() == 13, "
            "f'SCTP socket was allowed: fd={fd} errno={ctypes.get_errno()}'\n"
        )

    def test_network_allowed_filter_loads(self):
        """The network-allowed filter must BUILD: apply_seccomp_filter
        with allow_network=True returns without error in a child. This
        is the check that catches rule shapes libseccomp rejects (e.g.
        two comparators on the same argument in one rule) - RED when
        the filter cannot even be constructed."""
        _child(
            "from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter\n"
            "apply_seccomp_filter(blocked_syscalls=[], block_fork=True, allow_network=True)\n"
            "print('filter-loaded-ok')\n"
        )

    def test_plain_tcp_still_opens(self):
        # positive control: AF_INET, SOCK_STREAM, protocol 0 opens
        _child(
            "import ctypes, ctypes.util\n"
            "from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter\n"
            "apply_seccomp_filter(blocked_syscalls=[], block_fork=True, allow_network=True)\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "fd = libc.socket(2, 1, 0)\n"
            "assert fd >= 0, f'plain TCP socket refused: errno={ctypes.get_errno()}'\n"
            "import os\n"
            "os.close(fd)\n"
        )


# (name, args for libc.syscall, block_fork, expected errno, IPC cleanup child lines)
IPC_RMID = "if ret >= 0:\n"
_CASES = [
    ("unshare", (CLONE_NEWUSER,), True, 13, ""),
    ("setns", (-1, 0), True, 13, ""),
    ("add_key", (0, 0, 0, 0, -1), True, 13, ""),
    ("keyctl", (0,), True, 13, ""),
    ("request_key", (0, 0, 0, -1), True, 13, ""),
    ("shmget", (0, 4096, 0o600), True, 13, IPC_RMID + "    libc.shmctl(ret, 0, 0)\n"),
    ("msgget", (0, 0o600), True, 13, IPC_RMID + "    libc.msgctl(ret, 0, 0)\n"),
    ("semget", (0, 1, 0o600), True, 13, IPC_RMID + "    libc.semctl(ret, 0, 0, 0)\n"),
    ("mq_open", (0, 0), True, 13, ""),
    ("bpf", (0, 0), True, 13, ""),
    ("perf_event_open", (0, 0, 0, -1, 0), True, 13, ""),
    ("userfaultfd", (0,), True, 13, ""),
]


@pytest.mark.skipif(platform.system() != "Linux", reason="seccomp is Linux-only")
class TestMandatorySet:
    """The new mandatory blocked syscalls are refused in every mode:
    with the network filter off AND on."""

    @pytest.fixture(autouse=True)
    def _require_seccomp(self):
        try:
            import ctypes.util

            if ctypes.util.find_library("seccomp") is None and ctypes.util.find_library("libseccomp.so.2") is None:
                pytest.skip("libseccomp not available")
        except Exception:
            pytest.skip("libseccomp not available")

    @pytest.mark.parametrize("name,args,block_fork,want,cleanup", _CASES)
    @pytest.mark.parametrize("allow_network", [False, True])
    def test_mandatory_call_refused(self, name, args, block_fork, want, cleanup, allow_network):
        _syscall_child(name, args, block_fork, want, allow_network, cleanup)


@pytest.mark.skipif(platform.system() != "Linux", reason="seccomp is Linux-only")
class TestCloneNamespaceDenial:
    """With block_fork explicitly false, clone carrying CLONE_NEWUSER is
    denied (EACCES) and clone3 returns ENOSYS."""

    @pytest.fixture(autouse=True)
    def _require_seccomp(self):
        try:
            import ctypes.util

            if ctypes.util.find_library("seccomp") is None and ctypes.util.find_library("libseccomp.so.2") is None:
                pytest.skip("libseccomp not available")
        except Exception:
            pytest.skip("libseccomp not available")

    def test_clone_newuser_refused_when_fork_allowed(self):
        _syscall_child("clone", (CLONE_NEWUSER, 0), False, 13, True)

    def test_clone3_returns_enosys_when_fork_allowed(self):
        _syscall_child("clone3", (0, 0), False, 38, True)
