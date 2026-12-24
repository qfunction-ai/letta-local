"""Landlock and seccomp-BPF ctypes bindings for kernel-level sandboxing.

Pure Python module wrapping Landlock syscalls via ctypes and the seccomp
filter via libseccomp.so.2. No C extension, no compilation required.

libseccomp2 is already present in the Docker image (python:3.11-slim ->
Debian -> libseccomp2). No new dependency.

CRITICAL: When creating a Landlock ruleset, you MUST handle ALL access
rights available for the detected ABI version. Any right NOT included in
the handled_access_fs bitmask is ALLOWED by default. See the
LandlockSandboxConfig docstring for the full list per ABI version.
"""

import ctypes
import ctypes.util
import errno
import os
import struct

# --- Landlock constants (ABI v6) ---

PR_SET_NO_NEW_PRIVS = 38
LANDLOCK_CREATE_RULESET_VERSION = 1 << 0

# Landlock rule types
LANDLOCK_RULE_PATH_BENEATH = 1
LANDLOCK_RULE_NET_PORT = 2

# Filesystem access rights (ABI v1)
LANDLOCK_ACCESS_FS_EXECUTE      = 1 << 0
LANDLOCK_ACCESS_FS_WRITE_FILE   = 1 << 1
LANDLOCK_ACCESS_FS_READ_FILE    = 1 << 2
LANDLOCK_ACCESS_FS_READ_DIR     = 1 << 3
LANDLOCK_ACCESS_FS_REMOVE_DIR   = 1 << 4
LANDLOCK_ACCESS_FS_REMOVE_FILE  = 1 << 5
LANDLOCK_ACCESS_FS_MAKE_CHAR    = 1 << 6
LANDLOCK_ACCESS_FS_MAKE_DIR     = 1 << 7
LANDLOCK_ACCESS_FS_MAKE_REG     = 1 << 8
LANDLOCK_ACCESS_FS_MAKE_SOCK    = 1 << 9
LANDLOCK_ACCESS_FS_MAKE_FIFO    = 1 << 10
LANDLOCK_ACCESS_FS_MAKE_BLOCK   = 1 << 11
LANDLOCK_ACCESS_FS_MAKE_SYM     = 1 << 12
# ABI v2+
LANDLOCK_ACCESS_FS_REFER        = 1 << 13
# ABI v3+
LANDLOCK_ACCESS_FS_TRUNCATE     = 1 << 14
# ABI v5+
LANDLOCK_ACCESS_FS_IOCTL        = 1 << 15

# Network access rights (ABI v4+)
LANDLOCK_ACCESS_NET_BIND_TCP    = 1 << 0
LANDLOCK_ACCESS_NET_CONNECT_TCP = 1 << 1

# IPC scoping (ABI v6)
LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0
LANDLOCK_SCOPE_SIGNAL               = 1 << 1

# Short aliases for readability
FS_READ_FILE   = LANDLOCK_ACCESS_FS_READ_FILE
FS_READ_DIR    = LANDLOCK_ACCESS_FS_READ_DIR
FS_WRITE_FILE  = LANDLOCK_ACCESS_FS_WRITE_FILE
FS_MAKE_REG    = LANDLOCK_ACCESS_FS_MAKE_REG
FS_REMOVE_FILE = LANDLOCK_ACCESS_FS_REMOVE_FILE
FS_EXECUTE     = LANDLOCK_ACCESS_FS_EXECUTE
FS_MAKE_DIR    = LANDLOCK_ACCESS_FS_MAKE_DIR
FS_MAKE_CHAR   = LANDLOCK_ACCESS_FS_MAKE_CHAR
FS_MAKE_SOCK   = LANDLOCK_ACCESS_FS_MAKE_SOCK
FS_MAKE_FIFO   = LANDLOCK_ACCESS_FS_MAKE_FIFO
FS_MAKE_BLOCK  = LANDLOCK_ACCESS_FS_MAKE_BLOCK
FS_MAKE_SYM    = LANDLOCK_ACCESS_FS_MAKE_SYM
FS_REMOVE_DIR  = LANDLOCK_ACCESS_FS_REMOVE_DIR
FS_REFER       = LANDLOCK_ACCESS_FS_REFER
FS_TRUNCATE    = LANDLOCK_ACCESS_FS_TRUNCATE
FS_IOCTL       = LANDLOCK_ACCESS_FS_IOCTL
NET_BIND_TCP    = LANDLOCK_ACCESS_NET_BIND_TCP
NET_CONNECT_TCP = LANDLOCK_ACCESS_NET_CONNECT_TCP
SCOPE_ABSTRACT_UNIX_SOCKET = LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET
SCOPE_SIGNAL = LANDLOCK_SCOPE_SIGNAL

# All ABI v1 filesystem rights (for building handled_access_fs)
ABI_V1_FS_RIGHTS = (
    FS_READ_FILE | FS_READ_DIR | FS_WRITE_FILE | FS_MAKE_REG |
    FS_REMOVE_FILE | FS_REMOVE_DIR | FS_EXECUTE | FS_MAKE_DIR |
    FS_MAKE_CHAR | FS_MAKE_SOCK | FS_MAKE_FIFO | FS_MAKE_BLOCK |
    FS_MAKE_SYM
)

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)


class WrongKernelError(RuntimeError):
    """landlock_create_ruleset failed with an errno that is not
    ENOSYS/EOPNOTSUPP — the syscall number itself is wrong for this
    architecture, or the kernel rejected the call in a way the
    not-available fallback must not swallow."""


# x86_64 and aarch64 share the Landlock syscall numbers: 444
# (landlock_create_ruleset), 445 (landlock_add_rule), 446
# (landlock_restrict_self). 447 on x86_64 is memfd_secret, not a
# Landlock call.
_LANDLOCK_SYSCALLS = {
    "x86_64": (444, 445, 446),
    "aarch64": (444, 445, 446),
    "arm64": (444, 445, 446),
}


def _get_syscall_numbers():
    """Detect architecture and return correct Landlock syscall numbers.

    Returns:
        Tuple of (landlock_create_ruleset, landlock_add_rule, landlock_restrict_self)

    Raises:
        RuntimeError: If the architecture is not supported.
    """
    machine = os_uname_machine()
    if machine not in _LANDLOCK_SYSCALLS:
        raise RuntimeError(f"Unsupported architecture for Landlock: {machine}")
    return _LANDLOCK_SYSCALLS[machine]


def os_uname_machine():
    import os as _os

    return _os.uname().machine


def detect_landlock_abi() -> int:
    """Detect the Landlock ABI version available on this kernel.

    Returns:
        0 if Landlock is not available (ENOSYS or EOPNOTSUPP, or not Linux)
        1-7+ for the supported ABI version

    Raises:
        WrongKernelError: if the raw call fails with any errno other than
            ENOSYS or EOPNOTSUPP — a wrong syscall number or an unexpected
            rejection that the not-available fallback must not swallow.

    The return value from landlock_create_ruleset with
    LANDLOCK_CREATE_RULESET_VERSION IS the ABI version number.
    """
    try:
        SYS_create, _, _ = _get_syscall_numbers()
        result = _libc.syscall(SYS_create, None, 0, LANDLOCK_CREATE_RULESET_VERSION)
        if result >= 0:
            return result  # The return value IS the ABI version
        err = ctypes.get_errno()
        if err in (errno.ENOSYS, errno.EOPNOTSUPP):
            return 0  # Landlock genuinely not available on this kernel
        raise WrongKernelError(
            f"landlock_create_ruleset returned errno {err} ({errno.errorcode.get(err, '?')}) "
            "with syscall number "
            f"{SYS_create}: the Landlock syscall numbers are wrong for this "
            "architecture, or the kernel rejected the call unexpectedly. "
            "Refusing to silently treat this as 'Landlock not available'."
        )
    except WrongKernelError:
        raise
    except Exception as exc:
        # A non-errno failure (unsupported arch raised by
        # _get_syscall_numbers, etc.) propagates as-is when it is already
        # a WrongKernelError-like condition; the arch refusal stays.
        raise WrongKernelError(f"Landlock detection failed: {exc}") from exc


def prctl_set_no_new_privs():
    """Set PR_SET_NO_NEW_PRIVS to prevent privilege escalation.

    Required before Landlock. Once set, the process and its descendants
    cannot gain privileges via setuid/setgid binaries.
    """
    ret = _libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
    if ret != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")


def landlock_create_ruleset(handled_access_fs, handled_access_net=0, scope=0):
    """Create a Landlock ruleset and return its file descriptor.

    Args:
        handled_access_fs: Bitmask of ALL filesystem access rights to handle.
            Rights NOT in this bitmask are ALLOWED by default, so you MUST
            include all rights available for the detected ABI version.
        handled_access_net: Bitmask of network access rights (ABI v4+).
            0 means no network rights are handled (network is unrestricted).
        scope: Bitmask of IPC scoping (ABI v6+).

    Returns:
        File descriptor for the new ruleset.
    """
    SYS_create, _, _ = _get_syscall_numbers()
    # struct landlock_ruleset_attr {
    #   __u64 handled_access_fs;
    #   __u64 handled_access_net;
    #   __u64 scoped;
    # }
    attr = struct.pack("QQQ", handled_access_fs, handled_access_net, scope)
    fd = _libc.syscall(SYS_create, attr, len(attr), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    return fd


def landlock_add_path_rule(ruleset_fd, path, allowed_access):
    """Add a path-beneath rule to the ruleset.

    Args:
        ruleset_fd: File descriptor from landlock_create_ruleset.
        path: Directory path to allow access to (recursively).
        allowed_access: Bitmask of access rights to allow on this path.

    Raises:
        OSError: If the rule cannot be added (e.g., path doesn't exist).
    """
    _, SYS_add, _ = _get_syscall_numbers()
    dir_fd = os.open(path, os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
    # struct landlock_path_beneath_attr {
    #   __u64 allowed_access;
    #   __s32 parent_fd;
    #   __s32 reserved;
    # }
    attr = struct.pack("Qii", allowed_access, dir_fd, 0)
    ret = _libc.syscall(SYS_add, ruleset_fd, LANDLOCK_RULE_PATH_BENEATH, attr, 0)
    os.close(dir_fd)
    if ret != 0:
        raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path}")


def landlock_add_net_rule(ruleset_fd, allowed_access, port=0):
    """Add a net port rule to the ruleset (ABI v4+).

    Args:
        ruleset_fd: File descriptor from landlock_create_ruleset.
        allowed_access: Bitmask of network access rights (NET_BIND_TCP or NET_CONNECT_TCP).
        port: Concrete TCP port number (0-65535). NOTE: port 0 is a real
            port number in Landlock, NOT a wildcard — a rule for port 0
            matches traffic on port 0 only. To allow "any port", add rules
            for each port explicitly (or handle the net right with no
            rule, which denies all — the deny-by-default design).

    Raises:
        OSError: If the rule cannot be added.
    """
    _, SYS_add, _ = _get_syscall_numbers()
    # struct landlock_net_port_attr: the kernel layout is
    #   __u64 allowed_access;  <- FIRST
    #   __u64 port;            <- SECOND
    # (include/uapi/linux/landlock.h). The previous pack was reversed, so
    # every net rule was rejected (EINVAL) and the wrapper degraded to
    # net-unrestricted; 's fail-closed then refused ALL network tools
    # on every host.
    # Note on port: port 0 is a real port number, NOT a wildcard. Callers
    # probing rule support should pass a concrete port.
    attr = struct.pack("QQ", allowed_access, port)
    ret = _libc.syscall(SYS_add, ruleset_fd, LANDLOCK_RULE_NET_PORT, attr, 0)
    if ret != 0:
        raise OSError(ctypes.get_errno(), "landlock_add_rule (net) failed")


def landlock_restrict_self(ruleset_fd):
    """Apply the Landlock ruleset to the current process.

    Once applied, the restrictions are IRREVERSIBLE — the process and all
    its descendants cannot relax them.
    """
    _, _, SYS_restrict = _get_syscall_numbers()
    ret = _libc.syscall(SYS_restrict, ruleset_fd, 0)
    if ret != 0:
        raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")


# enum scmp_compare from seccomp.h: NE=1, LT=2, LE=3, EQ=4, GE=5, GT=6,
# MASKED_EQ=7. Pinned by tests/security/test_seccomp_hardening.py so a
# wrong value fails everywhere, not only on Linux.
_SCMP_CMP_EQ = 4        # equal comparator
_SCMP_CMP_GE = 5        # greater-or-equal comparator
_SCMP_CMP_GT = 6        # greater-than comparator
_SCMP_CMP_LT = 2        # less-than comparator
_SCMP_CMP_MASKED_EQ = 7  # (arg & datum_a) == datum_b — for masked type fields


def apply_seccomp_filter(blocked_syscalls, block_fork=True, allow_network=False, tool_pid=None):
    """Install a seccomp filter via libseccomp.so.2.

    Uses libseccomp's high-level API instead of raw BPF construction.
    libseccomp2 is already present in the Docker image (python:3.11-slim
    -> Debian -> libseccomp2). No new dependency.

    CRITICAL: argtypes/restype must be set on all libseccomp functions.
    On aarch64, ctypes default argument conversion mangles the arguments
    (e.g., passing a Python string where an int is expected), making the
    seccomp filter silently non-functional. We also resolve syscall names
    to numbers via seccomp_syscall_resolve_name because seccomp_rule_add
    expects an int syscall number, not a string. On aarch64, some syscalls
    (e.g., fork) don't exist as discrete syscall numbers — resolve returns
    a negative value, and we skip those.

    Args:
        blocked_syscalls: List of syscall names to block (e.g., ["ptrace", "mount"]).
        block_fork: If True, block fork/clone/clone3/vfork.
        allow_network: If True, allow socket/connect/send/recv syscalls.
    """
    try:
        libseccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    except OSError:
        libseccomp = ctypes.CDLL(ctypes.util.find_library("seccomp"), use_errno=True)

    # v0.16.41: scmp_arg_cmp struct for argument rules.
    class _ScmpArgCmp(ctypes.Structure):
        _fields_ = [
            ("arg", ctypes.c_uint),
            ("op", ctypes.c_int),
            ("datum_a", ctypes.c_uint64),
            ("datum_b", ctypes.c_uint64),
        ]

    # Set argtypes/restype — REQUIRED on aarch64 where default conversion
    # mangles arguments. Without these, seccomp_rule_add silently fails
    # and the filter does nothing.
    libseccomp.seccomp_init.restype = ctypes.c_void_p
    libseccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    libseccomp.seccomp_rule_add.restype = ctypes.c_int
    libseccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    # v0.16.41: argument-compare rules.
    libseccomp.seccomp_rule_add_array.restype = ctypes.c_int
    libseccomp.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
        ctypes.POINTER(_ScmpArgCmp),
    ]
    libseccomp.seccomp_load.restype = ctypes.c_int
    libseccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    libseccomp.seccomp_release.restype = None
    libseccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    libseccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    libseccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]

    # SCMP_ACT_ALLOW = 0x7fff0000 (default: allow all, then block specific)
    SCMP_ACT_ALLOW = 0x7FFF0000
    SCMP_ACT_ERRNO = 0x00050000  # ERRNO(...): the errno we deliver is EACCES(13) — see apply_seccomp_filter

    ctx = libseccomp.seccomp_init(SCMP_ACT_ALLOW)
    if not ctx:
        raise OSError(ctypes.get_errno(), "seccomp_init failed")

    def _block_syscall(ctx, name):
        """Resolve a syscall name to its number and add a blocking rule.

        On aarch64, some syscalls (e.g., fork) don't exist as discrete
        entries — seccomp_syscall_resolve_name returns __NR_SCMP_ERROR
        (a negative number). We skip those rather than failing.
        """
        nr = libseccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
        if nr < 0:
            return  # Syscall doesn't exist on this arch (e.g., fork on aarch64)
        ret = libseccomp.seccomp_rule_add(ctx, SCMP_ACT_ERRNO | 13, nr, 0)
        if ret != 0:
            raise OSError(ctypes.get_errno(), f"seccomp_rule_add failed for {name} (nr={nr})")

    try:
        # Block fork/clone/clone3/vfork
        if block_fork:
            for name in ("fork", "clone", "clone3", "vfork"):
                _block_syscall(ctx, name)
        else:
            # block_fork explicitly false: process creation stays allowed,
            # but namespace creation is still denied (CLONE_NEW* flags),
            # and clone3 returns ENOSYS — its flags sit in a struct
            # seccomp cannot read, so glibc falls back to clone.
            _clone_nr = libseccomp.seccomp_syscall_resolve_name(b"clone")
            if _clone_nr >= 0:
                _CLONE_FLAGS = {
                    "CLONE_NEWNS": 0x00020000,
                    "CLONE_NEWCGROUP": 0x02000000,
                    "CLONE_NEWUTS": 0x04000000,
                    "CLONE_NEWIPC": 0x08000000,
                    "CLONE_NEWUSER": 0x10000000,
                    "CLONE_NEWPID": 0x20000000,
                    "CLONE_NEWNET": 0x40000000,
                }
                for _label, _flag in _CLONE_FLAGS.items():
                    _rule = (_ScmpArgCmp * 1)(
                        _ScmpArgCmp(arg=0, op=_SCMP_CMP_MASKED_EQ, datum_a=_flag, datum_b=_flag)
                    )
                    ret = libseccomp.seccomp_rule_add_array(
                        ctx, SCMP_ACT_ERRNO | 13, _clone_nr, 1, _rule
                    )
                    if ret != 0:
                        raise OSError(ctypes.get_errno(), f"seccomp clone {_label} rule failed")
            _clone3_nr = libseccomp.seccomp_syscall_resolve_name(b"clone3")
            if _clone3_nr >= 0:
                ret = libseccomp.seccomp_rule_add(ctx, SCMP_ACT_ERRNO | 38, _clone3_nr, 0)
                if ret != 0:
                    raise OSError(ctypes.get_errno(), "seccomp clone3 ENOSYS rule failed")

        # The mandatory set (every mode): namespace switching, the kernel
        # keyring, SysV IPC, POSIX message queues, and the kernel-programming
        # surfaces an unprivileged tool has no business calling.
        for name in (
            "unshare", "setns",
            "add_key", "keyctl", "request_key",
            "shmget", "shmat", "shmctl", "shmdt",
            "msgget", "msgsnd", "msgrcv", "msgctl",
            "semget", "semop", "semtimedop", "semctl",
            "mq_open", "mq_unlink", "mq_timedsend", "mq_timedreceive",
            "mq_notify", "mq_getsetattr",
            "bpf", "perf_event_open", "userfaultfd",
        ):
            _block_syscall(ctx, name)

        # Signal scope to OTHER processes (ABI 4-5 kernels have no
        # Landlock signal scope, so seccomp is the only bound): the tool
        # may signal itself, not siblings or other uids' processes.
        # kill/tgkill take the target first (pid/tgid), and
        # rt_sigqueueinfo/rt_tgsigqueueinfo take it first too (tgid);
        # the target is always in the FIRST argument. One comparator per
        # rule.
        if tool_pid is not None:
            _pid = int(tool_pid)

            def _refuse_when_arg0_not_own_pid(name, arg_index=0):
                nr = libseccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
                if nr < 0:
                    return  # syscall doesn't exist on this arch
                for op in (_SCMP_CMP_GT, _SCMP_CMP_LT):
                    _rule = (_ScmpArgCmp * 1)(
                        _ScmpArgCmp(arg=arg_index, op=op, datum_a=_pid, datum_b=0)
                    )
                    ret = libseccomp.seccomp_rule_add_array(
                        ctx, SCMP_ACT_ERRNO | 13, nr, 1, _rule
                    )
                    if ret != 0:
                        raise OSError(ctypes.get_errno(), f"seccomp {name} scope rule failed")

            _refuse_when_arg0_not_own_pid("kill")
            _refuse_when_arg0_not_own_pid("tgkill")
            # rt_sigqueueinfo(tgid, sig, info) and
            # rt_tgsigqueueinfo(tgid, sig, uinfo) name the TARGET
            # process in the FIRST argument. The rule was checked on
            # arg 1, which is the SIGNAL NUMBER, so on the ABI 4-5
            # entry points a tool could signal another process whenever
            # its own pid happened to fit the signal-number range.
            _refuse_when_arg0_not_own_pid("rt_sigqueueinfo", arg_index=0)
            _refuse_when_arg0_not_own_pid("rt_tgsigqueueinfo", arg_index=0)
            # these two name their target first and have no self-signal
            # use: refused outright
            _block_syscall(ctx, "tkill")
            _block_syscall(ctx, "pidfd_send_signal")

        # Block additional syscalls
        for name in blocked_syscalls:
            _block_syscall(ctx, name)

        # If network is NOT allowed, block socket/connect/etc.
        if not allow_network:
            for name in ("socket", "connect", "bind", "listen",
                         "accept", "sendto", "recvfrom"):
                _block_syscall(ctx, name)
        else:
            # Network-enabled tools may open ONLY plain TCP sockets: the
            # filter is an ALLOW-LIST over the socket() arguments —
            # family in {AF_INET, AF_INET6}, masked type == SOCK_STREAM,
            # protocol in {0, IPPROTO_TCP}. Everything else gets EACCES:
            # MPTCP (protocol 262) bypassed Landlock's TCP port rules
            # (a reserved port refused over TCP connected over MPTCP),
            # AF_VSOCK was allowed, and UDP/raw sockets were reachable.
            # Each allow-rule is a conjunction (AND) of comparisons; the
            # rules are ORed by seccomp, so one match = allowed.
            _socket_nr = libseccomp.seccomp_syscall_resolve_name(b"socket")
            if _socket_nr >= 0:
                # Allow-list: a socket() call is refused unless it is
                # plain TCP - family AF_INET or AF_INET6, masked type
                # SOCK_STREAM, protocol 0 or IPPROTO_TCP. Everything else
                # gets EACCES: MPTCP (262) bypassed Landlock's TCP port
                # rules, AF_VSOCK was open, and UDP/raw were reachable.
                # libseccomp allows at most ONE comparator per argument
                # within a rule, so the complement is spelled as single-
                # comparator deny rules that seccomp ORs (a socket call is
                # refused if any rule matches):
                #   family: EQ 0..9 except 2/10, plus GE 11 (catches every
                #   higher family; negative values compare as large
                #   unsigned, so they fall into GE too);
                #   masked type: EQ t for every t in 0..15 except
                #   SOCK_STREAM (1);
                #   protocol: EQ 1..5, plus GT 6 (0 and TCP stay allowed;
                #   negative protocols compare as large unsigned, caught
                #   by GT).
                _SOCK_TYPE_MASK = 0xF
                _SOCK_STREAM = 1
                _IPPROTO_TCP = 6

                # families: everything except AF_INET (2) / AF_INET6 (10)
                for _fam in (0, 1, 3, 4, 5, 6, 7, 8, 9):
                    _rule = (_ScmpArgCmp * 1)(
                        _ScmpArgCmp(arg=0, op=_SCMP_CMP_EQ, datum_a=_fam, datum_b=0)
                    )
                    ret = libseccomp.seccomp_rule_add_array(
                        ctx, SCMP_ACT_ERRNO | 13, _socket_nr, 1, _rule
                    )
                    if ret != 0:
                        raise OSError(ctypes.get_errno(), f"seccomp family rule failed ({_fam})")
                _rule = (_ScmpArgCmp * 1)(
                    _ScmpArgCmp(arg=0, op=_SCMP_CMP_GE, datum_a=11, datum_b=0)
                )
                ret = libseccomp.seccomp_rule_add_array(
                    ctx, SCMP_ACT_ERRNO | 13, _socket_nr, 1, _rule
                )
                if ret != 0:
                    raise OSError(ctypes.get_errno(), "seccomp high-family rule failed")

                # masked types: everything except SOCK_STREAM (1)
                for _ty in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
                    _rule = (_ScmpArgCmp * 1)(
                        _ScmpArgCmp(arg=1, op=_SCMP_CMP_MASKED_EQ, datum_a=_SOCK_TYPE_MASK, datum_b=_ty)
                    )
                    ret = libseccomp.seccomp_rule_add_array(
                        ctx, SCMP_ACT_ERRNO | 13, _socket_nr, 1, _rule
                    )
                    if ret != 0:
                        raise OSError(ctypes.get_errno(), f"seccomp non-STREAM type rule failed ({_ty})")

                # protocols: everything except 0 and IPPROTO_TCP (6)
                for _proto in (1, 2, 3, 4, 5):
                    _rule = (_ScmpArgCmp * 1)(
                        _ScmpArgCmp(arg=2, op=_SCMP_CMP_EQ, datum_a=_proto, datum_b=0)
                    )
                    ret = libseccomp.seccomp_rule_add_array(
                        ctx, SCMP_ACT_ERRNO | 13, _socket_nr, 1, _rule
                    )
                    if ret != 0:
                        raise OSError(ctypes.get_errno(), f"seccomp protocol rule failed ({_proto})")
                _rule = (_ScmpArgCmp * 1)(
                    _ScmpArgCmp(arg=2, op=_SCMP_CMP_GT, datum_a=_IPPROTO_TCP, datum_b=0)
                )
                ret = libseccomp.seccomp_rule_add_array(
                    ctx, SCMP_ACT_ERRNO | 13, _socket_nr, 1, _rule
                )
                if ret != 0:
                    raise OSError(ctypes.get_errno(), "seccomp high-protocol rule failed")

        # Load the filter
        ret = libseccomp.seccomp_load(ctx)
        if ret != 0:
            raise OSError(ctypes.get_errno(), "seccomp_load failed")
    finally:
        libseccomp.seccomp_release(ctx)
