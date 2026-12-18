#!/usr/bin/env python3
"""Landlock sandbox wrapper for Letta tool execution.

Usage: python3 letta_landlock_wrapper.py --config <json> -- <python> <script> [args...]

This script applies Landlock filesystem/network restrictions and a seccomp-BPF
syscall filter, then execs the tool execution script. It is launched as a
separate process by AsyncToolSandboxLandlock to avoid fork-in-thread issues.

CRITICAL SECURITY DESIGN:
    Landlock's default-allow model means any access right NOT included in
    the handled_access_fs bitmask is ALLOWED. This wrapper handles ALL rights
    available for the detected ABI version, then allows specific rights on
    specific paths. Any right NOT granted by a path rule is DENIED.
"""

import json
import os
import sys


def main():
    # Parse args: --config <json> -- <python> <script> [args...]
    try:
        separator = sys.argv.index("--")
    except ValueError:
        print("Usage: letta_landlock_wrapper.py --config <json> -- <python> <script> [args...]", file=sys.stderr)
        sys.exit(1)

    config_json = sys.argv[2]  # after --config
    exec_args = sys.argv[separator + 1:]  # [python_executable, script_path, ...]

    if not exec_args:
        print("Error: no execution arguments after --", file=sys.stderr)
        sys.exit(1)

    config = json.loads(config_json)

    # (.41): the tool's environment arrives on stdin, not in this
    # process's own environment, and is applied only at execve below —
    # after Landlock and seccomp. This process runs unsandboxed until then.
    tool_env = _read_tool_env(config)

    # Apply sandbox restrictions
    apply_landlock(config)
    apply_seccomp(config)
    apply_rlimits(config)

    # Replace this process with the tool script
    if tool_env is None:
        os.execvp(exec_args[0], exec_args)
    else:
        os.execvpe(exec_args[0], exec_args, tool_env)


def _read_tool_env(config):
    """read the tool environment (a JSON object of str -> str) from
    stdin when the server sends it (config env_from_stdin), then point fd 0
    at /dev/null so the tool never inherits the pipe. Malformed or missing
    input refuses the run. Returns None for direct invocations without
    env_from_stdin (the process environment is then used as before)."""
    if not config.get("env_from_stdin"):
        return None
    try:
        raw = sys.stdin.buffer.read()
        env = json.loads(raw.decode("utf-8"))
    except Exception:
        env = None
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and k and "=" not in k and "\0" not in k and "\0" not in v
        for k, v in env.items()
    ):
        print(
            "LandlockWrapperConfigError: the tool environment on stdin is missing "
            "or malformed; refusing to run the tool.",
            file=sys.stderr,
        )
        sys.exit(1)
    fd = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(fd, 0)
    finally:
        os.close(fd)
    return env


def _unsandboxed_opt_in(config):
    """the ABI<1 opt-in is the SERVER's LETTA_ALLOW_UNSANDBOXED, which
    the server copies into the config. This process's own environment is
    never consulted: before this change it was the tool's environment, so a tool
    configuration could opt itself out of the sandbox."""
    return str(config.get("allow_unsandboxed") or "").lower() == "true"


def _weak_abi_opt_in(config):
    """the opt-in for Landlock ABI 1-2 is the SERVER's
    LETTA_ALLOW_LANDLOCK_ABI_BELOW_3, copied into the config."""
    return str(config.get("allow_landlock_abi_below_3") or "").lower() == "true"


def _probe_net_rules(abi, NET_BIND_TCP, NET_CONNECT_TCP, landlock_create_ruleset, landlock_add_net_rule, config):
    """Probe whether the kernel actually supports Landlock network rules.

    Some kernels report ABI >= 4 but the landlock_add_rule syscall for
    LANDLOCK_RULE_NET_PORT fails (e.g. Docker Desktop VMs, restricted
    containers). Returns True if net rules work, False if they don't.
    """
    if abi < 4:
        return False

    # Create a throwaway ruleset to test network rule support
    test_fd = landlock_create_ruleset(0, NET_BIND_TCP | NET_CONNECT_TCP, 0)
    try:
        # probe with a REAL port (443). Port 0 is a literal port in
        # Landlock, not a wildcard — a port-0 probe tested nothing useful.
        landlock_add_net_rule(test_fd, NET_CONNECT_TCP, port=443)
        if config.get("allow_tcp_bind"):
            landlock_add_net_rule(test_fd, NET_BIND_TCP, port=443)
        return True
    except OSError:
        return False
    finally:
        os.close(test_fd)


def apply_landlock(config):
    """Apply Landlock filesystem and network restrictions.

    Handles ALL access rights for the detected ABI version to prevent
    the default-allow security hole. Any right not explicitly allowed
    via a path rule is denied.
    """
    from letta.services.tool_sandbox._landlock_ctypes import (
        prctl_set_no_new_privs,
        landlock_create_ruleset,
        landlock_add_path_rule,
        landlock_add_net_rule,
        landlock_restrict_self,
        detect_landlock_abi,
        # Access right constants
        ABI_V1_FS_RIGHTS,
        FS_READ_FILE, FS_READ_DIR, FS_WRITE_FILE, FS_MAKE_REG,
        FS_REMOVE_FILE, FS_REMOVE_DIR, FS_EXECUTE, FS_MAKE_DIR,
        FS_REFER, FS_TRUNCATE, FS_IOCTL,
        NET_BIND_TCP, NET_CONNECT_TCP,
        SCOPE_ABSTRACT_UNIX_SOCKET, SCOPE_SIGNAL,
    )

    abi = detect_landlock_abi()
    if abi < 1:
        # v0.16.37: FAIL CLOSED. The old behavior silently ran
        # tool code unsandboxed — a kernel without Landlock meant every
        # sandboxed tool escaped its sandbox with no signal. Now the tool
        # fails loudly through the normal tool-error path unless the
        # operator explicitly opts in with LETTA_ALLOW_UNSANDBOXED=true
        # (v0.16.31 flag pattern).
        if _unsandboxed_opt_in(config):
            print(
                "Landlock not available (ABI < 1); LETTA_ALLOW_UNSANDBOXED=true set, "
                "running unsandboxed by explicit operator opt-in",
                file=sys.stderr,
            )
            return
        print(
            "Landlock not available (ABI < 1) and LETTA_ALLOW_UNSANDBOXED is not set. "
            "Refusing to run tool code unsandboxed. "
            "Set LETTA_ALLOW_UNSANDBOXED=true to explicitly opt in to unsandboxed execution.",
            file=sys.stderr,
        )
        sys.exit(1)

    # CRITICAL: Handle ALL access rights for the detected ABI version.
    # Landlock's design: any access right NOT included in handled_access_fs
    # is ALLOWED by default. If you only handle WRITE_FILE and MAKE_REG but
    # don't handle TRUNCATE (ABI v3+), the sandboxed code can truncate any
    # file on the system. We must handle every right available at this ABI
    # version, then allow specific rights on specific paths via rules.
    handled_fs = ABI_V1_FS_RIGHTS
    if abi >= 2:
        handled_fs |= FS_REFER
    if abi >= 3:
        handled_fs |= FS_TRUNCATE
    if abi >= 5:
        handled_fs |= FS_IOCTL

    # Probe whether the kernel actually supports network rules.
    # If it doesn't, we MUST NOT include NET rights in handled_net —
    # otherwise Landlock would deny ALL network access (handled but no
    # rules allow it), breaking any tool that makes HTTP calls.
    net_supported = _probe_net_rules(
        abi, NET_BIND_TCP, NET_CONNECT_TCP,
        landlock_create_ruleset, landlock_add_net_rule, config,
    )

    handled_net = 0
    if net_supported:
        handled_net = NET_BIND_TCP | NET_CONNECT_TCP
    elif config.get("allow_tcp_connect") or config.get("allow_tcp_bind"):
        # (maintainer decision): FAIL CLOSED for network-enabled tools. A
        # kernel that cannot enforce Landlock net-port rules cannot enforce
        # the network boundary this tool was configured with. Degrading to
        # unrestricted networking would silently strip the sandbox's
        # network policy. Refuse with a named, actionable error.
        # (.41): at ANY ABI — the old `abi >= 4` guard let ABI 1-3
        # kernels (no net rules at all) run network tools with
        # unrestricted networking.
        _why = (
            "reports Landlock ABI >= 4 but rejects Landlock network rules "
            "(net-port add_rule fails)"
            if abi >= 4
            else f"has Landlock ABI {abi}, and network rules need ABI >= 4"
        )
        print(
            f"ERROR: network-enabled tool refused: this kernel {_why}, so the "
            "network boundary cannot be enforced. Tool config "
            "requests allow_tcp_connect="
            f"{bool(config.get('allow_tcp_connect'))} allow_tcp_bind="
            f"{bool(config.get('allow_tcp_bind'))}. "
            "Resolution: run the container on a kernel that accepts Landlock "
            "net-port rules, or mark the tool as NOT requires_network if it "
            "truly needs no network.",
            file=sys.stderr,
        )
        # Parser-compatible tail: parse_stderr_error_msg matches
        # "SomeError: message" on the last stderr lines; end with a line it
        # can extract so the operator sees the refusal in the tool_return
        # instead of an empty error.
        print(
            "LandlockNetworkUnsupportedError: kernel cannot enforce Landlock "
            "network rules; refusing network-enabled tool (fail-closed). "
            "Resolution: use a kernel that accepts Landlock net-port rules.",
            file=sys.stderr,
        )
        sys.exit(1)

    # v0.16.42: ABI 1-2 can't restrict truncate (ABI 3 adds it), so
    # sandboxed code could truncate any file the sandbox uid may write. Refuse
    # by default; the operator can accept the gap with the server's
    # LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true. (chmod, chown, xattr and utime
    # aren't Landlock rights on any ABI; the separate sandbox uid covers them.)
    if abi < 3:
        if not _weak_abi_opt_in(config):
            print(
                f"ERROR: tool refused: this kernel has Landlock ABI {abi}, which can't restrict file "
                "truncation (needs ABI >= 3, Linux 6.2+). Set LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true in the "
                "server environment to accept that gap.",
                file=sys.stderr,
            )
            print(
                f"LandlockABITooOldError: Landlock ABI {abi} < 3; refusing (fail-closed). "
                "Resolution: a kernel with Landlock ABI >= 3, or LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(
            f"Landlock ABI {abi} < 3: file truncation is not restricted; "
            "LETTA_ALLOW_LANDLOCK_ABI_BELOW_3=true set by the operator",
            file=sys.stderr,
        )

    scope = 0
    if abi >= 6:
        scope = SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL

    # Create ruleset
    prctl_set_no_new_privs()
    ruleset_fd = landlock_create_ruleset(handled_fs, handled_net, scope)

    try:
        # Add path rules for allowed read paths
        for path in config.get("allowed_read_paths", []):
            try:
                landlock_add_path_rule(ruleset_fd, path, FS_READ_FILE | FS_READ_DIR)
            except (FileNotFoundError, OSError) as e:
                print(f"Skipping non-existent path {path}: {e}", file=sys.stderr)

        # Add path rules for allowed write paths
        for path in config.get("allowed_write_paths", []):
            try:
                landlock_add_path_rule(ruleset_fd, path,
                    FS_READ_FILE | FS_READ_DIR | FS_WRITE_FILE | FS_MAKE_REG |
                    FS_REMOVE_FILE | FS_REMOVE_DIR | FS_MAKE_DIR)
            except (FileNotFoundError, OSError) as e:
                print(f"Skipping non-existent path {path}: {e}", file=sys.stderr)

        # Add path rules for allowed execute paths
        for path in config.get("allowed_execute_paths", []):
            try:
                landlock_add_path_rule(ruleset_fd, path, FS_EXECUTE | FS_READ_FILE | FS_READ_DIR)
            except (FileNotFoundError, OSError) as e:
                print(f"Skipping non-existent path {path}: {e}", file=sys.stderr)

        # Add /proc/self (read only, no /proc broadly)
        try:
            landlock_add_path_rule(ruleset_fd, "/proc/self", FS_READ_FILE | FS_READ_DIR)
        except (FileNotFoundError, OSError):
            pass  # /proc/self should always exist, but be safe

        # Add network rules if kernel actually supports them.
        # follow-up): with the struct fix, a rule's port is
        # LITERAL — the old port-less calls allowed ONLY port 0. Connect is
        # granted per allowed port from allowed_tcp_connect_ports; each rule
        # is one (right, port) pair. The default (net_ports) includes
        # 53 for DNS over TCP, and the list is validated here too, so a
        # reserved port (internal datastores, server API) is refused even if
        # a config reached the wrapper without the schema's check.
        if net_supported:
            if config.get("allow_tcp_connect"):
                from letta.services.tool_sandbox.net_ports import DEFAULT_TCP_CONNECT_PORTS, validate_connect_ports

                ports = config.get("allowed_tcp_connect_ports")
                try:
                    ports = validate_connect_ports(list(ports) if ports else list(DEFAULT_TCP_CONNECT_PORTS))
                except ValueError as e:
                    print(f"ERROR: network-enabled tool refused: {e}", file=sys.stderr)
                    print(f"LandlockConfigError: {e}", file=sys.stderr)
                    sys.exit(1)
                for _p in ports:
                    landlock_add_net_rule(ruleset_fd, NET_CONNECT_TCP, port=_p)
            # Bind: network tools don't need it (they connect out). Handle
            # the right in the ruleset (so it's DENIED, not default-allowed)
            # and add NO bind rule — bind is denied entirely.
            if config.get("allow_tcp_bind"):
                # Only grant bind when explicitly requested AND only on the
                # specific ports requested; otherwise the right stays handled
                # with no rule = denied.
                ports = config.get("allowed_tcp_bind_ports") or []
                for _p in ports:
                    landlock_add_net_rule(ruleset_fd, NET_BIND_TCP, port=_p)

        # Apply the sandbox — IRREVERSIBLE
        landlock_restrict_self(ruleset_fd)
    finally:
        os.close(ruleset_fd)


def apply_seccomp(config):
    """Apply seccomp-BPF syscall filter via libseccomp."""
    from letta.services.tool_sandbox._landlock_ctypes import apply_seccomp_filter

    # v0.16.41: the MANDATORY set is always applied on top
    # of any configured list — io_uring creates/connects sockets in-kernel,
    # invisible to socket()-based seccomp rules. A config cannot remove it.
    blocked = config.get("blocked_syscalls", [])
    MANDATORY_BLOCKED = [
        "ptrace", "mount", "umount2", "chroot",
        "pivot_root", "reboot", "swapon", "swapoff",
        "init_module", "finit_module", "delete_module",
        "kexec_load", "kexec_file_load",
        "io_uring_setup", "io_uring_enter", "io_uring_register",
    ]
    for _name in MANDATORY_BLOCKED:
        if _name not in blocked:
            blocked.append(_name)
    block_fork = config.get("block_fork", True)
    allow_network = config.get("allow_tcp_connect", False)
    # The wrapper's own pid is the tool's pid: execve keeps the pid, so
    # self-signals keep working while signals to any other process are
    # refused. NOTE: with block_fork false a tool can create children,
    # but it cannot SIGNAL them (their pids differ from this pid) —
    # child signalling is out of scope for this boundary.
    apply_seccomp_filter(
        blocked, block_fork=block_fork, allow_network=allow_network, tool_pid=os.getpid()
    )


def apply_rlimits(config):
    """Resource limits, set before exec (unprivileged, every mode).

    Values come from the server config (operator settings, shown in admin
    posture). RLIMIT_AS is unset by default (an operator opt-in via
    rlimit_as_bytes; it interacts badly with some allocators). RLIMIT_NPROC
    is deliberately NOT set: it is per uid, and in the reduced-isolation
    mode the same uid runs the server — the tool could consume the
    server's process budget."""
    import resource

    def _set(which, value):
        resource.setrlimit(which, (value, value))

    _set(resource.RLIMIT_CORE, config.get("rlimit_core", 0))
    _set(resource.RLIMIT_NOFILE, config.get("rlimit_nofile", 256))
    _set(resource.RLIMIT_FSIZE, config.get("rlimit_fsize", 64 * 1024 * 1024))
    _set(resource.RLIMIT_CPU, config.get("rlimit_cpu_seconds", 185))
    _as = config.get("rlimit_as_bytes")
    if _as:
        _set(resource.RLIMIT_AS, int(_as))


if __name__ == "__main__":
    main()
