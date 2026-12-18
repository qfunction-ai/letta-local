"""Landlock + seccomp-BPF sandbox for Letta tool execution.

Architecturally similar to AsyncToolSandboxLocal (subprocess + stdout markers)
but with kernel-level restrictions applied by a wrapper script before the
tool code executes. The restrictions are IRREVERSIBLE once applied.

The wrapper is launched as a separate process via asyncio.create_subprocess_exec()
with close_fds=True. No fork from the multi-threaded parent, no preexec_fn,
no deadlock risk.
"""

import asyncio
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from typing import Any, Dict, Optional

from pydantic.config import JsonDict

from letta.log import get_logger
from letta.otel.tracing import log_event, trace_method
from letta.schemas.agent import AgentState
from letta.schemas.enums import SandboxType
from letta.schemas.sandbox_config import SandboxConfig
from letta.schemas.tool import Tool
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.services.helpers.tool_execution_helper import (
    build_pip_subprocess_env,
    create_venv_for_local_sandbox,
    find_python_executable,
    install_pip_requirements_for_sandbox,
    refuse_tool_venv,
)
from letta.services.helpers.tool_parser_helper import parse_stdout_best_effort
from letta.services.tool_sandbox.base import AsyncToolSandboxBase
from letta.utils import get_friendly_error_msg, parse_stderr_error_msg, safe_create_task

logger = get_logger(__name__)

# v0.16.37: the sandbox passes an isolated-mode flag, which Python < 3.11
# rejects (fail-closed). A base-image downgrade would otherwise surface as
# opaque per-tool failures. Log the interpreter version once per distinct
# interpreter path so the cause is visible in the first log lines.
_LOGGED_INTERPRETERS: set = set()


def with_server_pythonpath(code: str) -> str:
    """Prepend the SERVER process's own PYTHONPATH entries to the tool
    script's sys.path — isolated mode (-I) ignores the environment
    variable, so sidecar packages in /extra-packages would otherwise be
    unimportable. The entries come from this process's os.environ only,
    never from a stored or app-supplied value. The prologue goes AFTER
    any leading `from __future__` lines: a future import must be the
    first statement in the file."""
    import json as _jsonmod

    server_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if not server_pp:
        return code
    prologue = (
        "import sys as _letta_sys\n"
        f"for _p in {_jsonmod.dumps(server_pp)}:\n"
        "    if _p not in _letta_sys.path:\n"
        "        _letta_sys.path.insert(0, _p)\n"
        "del _letta_sys\n"
    )
    lines = code.splitlines(keepends=True)
    cut = 0
    for line in lines:
        stripped = line.strip()
        if stripped == "" or stripped.startswith("#") or (cut == 0 and stripped.startswith('"""')):
            # a docstring START at position 0: the future-import scan stops there
            if stripped.startswith('"""'):
                break
            cut += 1
            continue
        if stripped.startswith("from __future__ import "):
            cut += 1
            continue
        break
    return "".join(lines[:cut]) + prologue + "".join(lines[cut:])


def _log_interpreter_version_once(python_executable: str) -> None:
    key = os.path.realpath(python_executable)
    if key in _LOGGED_INTERPRETERS:
        return
    _LOGGED_INTERPRETERS.add(key)
    try:
        version_str = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        same_process = os.path.realpath(sys.executable) == key
        logger.info(
            f"Landlock sandbox interpreter: {python_executable} "
            f"(python {version_str}{'' if same_process else ' — venv/specified interpreter, base version unverified'})"
        )
        if same_process and (sys.version_info.major, sys.version_info.minor) < (3, 11):
            logger.error(
                f"Interpreter {python_executable} is Python {version_str} (< 3.11): "
                "sandboxed tools will fail (-P flag unsupported). Upgrade the base image."
            )
    except Exception:
        _LOGGED_INTERPRETERS.discard(key)  # never let logging break execution


_reduced_isolation_warned = False


def decide_server_identity():
    """THE one identity decision for tool execution.

    Returns (mode, pwd_entry): mode is "root" (the privilege switch
    applies, the setpriv probe runs) or "reduced" (the server IS the
    sandbox uid: the reduced-isolation opt-in governs, the probe reads
    the probe file as itself, no setpriv). Raises RuntimeError for the
    named refusals:
    - the 'letta' user does not exist;
    - a non-root server whose uid differs from the sandbox uid (refused
      ALWAYS — the reduced-isolation opt-in does not cover it).

    Called at the top of run() BEFORE any write or chown, and consumed by
    the probe, the exec switch and the health reporting: no second copy
    of the rule."""
    import pwd as _pwd

    try:
        _pw = _pwd.getpwnam("letta")
    except KeyError as exc:
        from letta.services.helpers.tool_execution_helper import SandboxRefusalError

        raise SandboxRefusalError(
            "Sandbox uid unavailable: the 'letta' user does not exist in this "
            "environment. Sandboxed tool execution requires the separate sandbox "
            "uid refusing to run tools as the server uid. Use the "
            "published container image, or create the user (uid 1000) first."
        ) from exc

    euid = os.geteuid()
    if _pw.pw_uid == 0:
        # the 'letta' entry maps to uid 0: a root server's "switch" to it
        # would be a no-op and tools would run as root (38cde045 refused
        # this; keep refusing, whatever the server's own euid)
        from letta.services.helpers.tool_execution_helper import SandboxRefusalError

        raise SandboxRefusalError(
            "The sandbox user 'letta' maps to uid 0 (found pw_uid=0): there "
            "would be NO uid separation between the server and sandboxed "
            "tools. Refusing to run tools. Fix the account so the sandbox "
            "uid is non-root (the published image uses uid 1000)."
        )
    if _pw.pw_gid == 0:
        # the root switch would set group 0 (and a root-owned group grants
        # write access to root-owned paths); refuse whatever the euid
        raise RuntimeError(
            "The sandbox user 'letta' maps to group 0 (found pw_gid=0): the "
            "uid switch would put sandboxed tools in the root group. "
            "Refusing to run tools. Fix the account so the sandbox gid is "
            "non-root (the published image uses gid 1000)."
        )
    if euid == 0:
        return "root", _pw
    if euid != _pw.pw_uid:
        # a non-root server whose uid differs from the sandbox uid: the
        # privilege switch cannot apply and tools would run with NO uid
        # separation and NO documented mode covering it. Refuse always.
        raise RuntimeError(
            "The server is running as a uid that is neither root nor the "
            f"sandbox uid (server uid {euid}, sandbox uid {_pw.pw_uid}): tool "
            "executions cannot switch to the sandbox identity and would run "
            "with NO uid separation from the server. Refusing to run tools "
            "in this mode. Run the server as root (the published image), as "
            "the sandbox uid (1000:1000 with LETTA_SANDBOX_REDUCED_ISOLATION"
            "=1). On hosts where no uid separation is possible, tools stay refused."
        )
    # the server IS the sandbox uid: the reduced-isolation opt-in governs
    if os.environ.get("LETTA_SANDBOX_REDUCED_ISOLATION", "").strip().lower() not in ("1", "true", "yes"):
        raise RuntimeError(
            "The server is running as the sandbox uid: tool executions "
            "would run with NO uid separation from the server. Refusing "
            "to run tools in this mode. Either run "
            "the server as root (the published image), or set "
            "LETTA_SANDBOX_REDUCED_ISOLATION=1 "
            "to accept the reduced isolation explicitly."
        )
    # reduced mode: no switch happens, so tools inherit the server's
    # egid and supplementary groups — root-equivalent group membership
    # is refused here too
    if os.getegid() == 0:
        raise RuntimeError(
            "The server is running as the sandbox uid in reduced-isolation "
            "mode with an effective group 0 (egid 0): no uid switch happens, "
            "so sandboxed tools would inherit the root group. Refusing to "
            "run tools. Run the server with a non-root group (the published "
            "image uses gid 1000)."
        )
    if 0 in os.getgroups():
        raise RuntimeError(
            "The server is running as the sandbox uid in reduced-isolation "
            "mode with group 0 among its supplementary groups: no uid "
            "switch happens, so sandboxed tools would inherit those groups "
            "(group 0 grants write access to root-owned paths). Refusing "
            "to run tools. Remove the root group from the server's group "
            "membership."
        )
    return "reduced", _pw


def reduced_isolation_opt_in_active() -> bool:
    """Whether the same-uid reduced-isolation opt-in is active (the server
    uid equals the sandbox uid AND LETTA_SANDBOX_REDUCED_ISOLATION is set).
    Health reporting reads this so the reduced-isolation mode is visible to
    operators, mirroring the v0.16.37 honest-reporting precedent."""
    # the ONE rule: the reduced mode exists only when the identity
    # decision says "reduced"
    try:
        return decide_server_identity()[0] == "reduced"
    except RuntimeError:
        return False


class AsyncToolSandboxLandlock(AsyncToolSandboxBase):
    """Landlock sandbox backend for tool execution.

    Uses a wrapper script (letta_landlock_wrapper.py) that applies Landlock
    filesystem/network restrictions and a seccomp-BPF syscall filter before
    exec'ing the tool script. The wrapper is launched as a separate process
    to avoid fork-in-thread issues.
    """

    # process-lifetime cache for the traversal probe (PASS only).
    _traversal_probe_passed: bool = False

    def __init__(
        self,
        tool_name: str,
        args: JsonDict,
        user,
        tool_id: str,
        agent_id: Optional[str] = None,
        project_id: Optional[str] = None,
        force_recreate_venv=False,
        tool_object: Optional[Tool] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        sandbox_env_vars: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            tool_name,
            args,
            user,
            tool_id=tool_id,
            agent_id=agent_id,
            project_id=project_id,
            tool_object=tool_object,
            sandbox_config=sandbox_config,
            sandbox_env_vars=sandbox_env_vars,
        )
        self.force_recreate_venv = force_recreate_venv

    @trace_method
    async def run(
        self,
        agent_state: Optional[AgentState] = None,
        additional_env_vars: Optional[Dict] = None,
    ) -> ToolExecutionResult:
        """Run the tool in a Landlock sandbox.

        Launches the wrapper script as a separate subprocess. The wrapper
        applies Landlock + seccomp restrictions, then execs the tool script.
        """
        # THE identity decision comes FIRST — before any write, chown or
        # probe — so a refused identity raises the named uid error before
        # the fchowns can raise their generic permission error (which
        # would name the wrong cause).
        identity_mode, _decision_pw = decide_server_identity()

        if self.provided_sandbox_config:
            sbx_config = self.provided_sandbox_config
        else:
            sbx_config = await self.sandbox_config_manager.get_or_create_default_sandbox_config_async(
                sandbox_type=SandboxType.LANDLOCK, actor=self.user
            )
        landlock_config = sbx_config.get_landlock_config()
        # tool venvs are refused in .41 (before any env, venv or file work)
        refuse_tool_venv(landlock_config)

        # Prepare environment variables
        env = await self._gather_env_vars(agent_state, additional_env_vars, sbx_config.id, is_local=True)

        # Make sure sandbox directory exists
        sandbox_dir = os.path.expanduser(landlock_config.sandbox_dir)
        if not await asyncio.to_thread(lambda: os.path.exists(sandbox_dir) and os.path.isdir(sandbox_dir)):
            await asyncio.to_thread(os.makedirs, sandbox_dir)

        # If using a virtual environment, ensure it's prepared
        use_venv = landlock_config.use_venv
        venv_preparation_task = None
        if use_venv:
            venv_path = str(os.path.join(sandbox_dir, landlock_config.venv_name))
            venv_preparation_task = safe_create_task(
                self._prepare_venv(landlock_config, venv_path, env), label="prepare_venv"
            )

        # v0.16.37: per-execution isolation. Every
        # execution used to share one sandbox_dir — write-granted, cwd, and
        # sys.path[0] via the script location. One injection writing json.py
        # there hijacked every later tool run, for every agent, permanently;
        # concurrent runs could read each other's scripts (which carry
        # pickled agent state + decrypted secrets). Now: each execution gets
        # its own mkdtemp dir (0700), the shared sandbox_dir drops out of
        # BOTH read and write grants, and the interpreter runs with -P so
        # the script dir never lands on sys.path.
        code = await self.generate_execution_script(agent_state=agent_state, wrap_print_with_markers=True)

        exec_dir = await asyncio.to_thread(tempfile.mkdtemp, dir=sandbox_dir, prefix="exec-")
        # v0.16.41 note): the sandbox uid must be
        # able to REACH the exec dir (every parent traversable by uid 1000).
        # On a pre-.41 /root/.letta volume, /root is mode 700 — the
        # subprocess would die opaquely at exec. Fail HERE with the named
        # error instead. Cached per process: /root's mode doesn't change
        # while the server runs, and the probe spawns setpriv+cat — once
        # is enough (one process spawn per SERVER lifetime, not per call).
        # v0.16.41 root cause): the chown MUST precede the traversal
        # probe (the probe setpriv's to the sandbox uid).
        # v0.16.41: the ORDER is write-script -> fchown script (via
        # its own fd, while exec_dir is still root 0700) -> fchown exec_dir
        # -> probe. There is NO window where exec_dir is letta-owned while
        # root writes into it by path, and the script is never reopened by
        # path (O_NOFOLLOW on the mkstemp fd makes the fchown structural).
        _pw = _decision_pw  # the decision already resolved (and named the failures)

        async def write_temp_file(dir, content):
            """create the script, fchown it THROUGH the mkstemp fd
            (no path reopen — O_NOFOLLOW on the fd we already hold), while
            the parent dir is still root-owned 0700. No letta-uid process
            can reach it in this state, so there is no hardlink race."""
            def _write():
                # fchown/fchmod on the mkstemp fd BEFORE fdopen — no
                # path reopen at all (the comment and the code now agree;
                # the guarantee doesn't depend on the dir's mode).
                # fd ownership tracking — os.fdopen takes ownership
                # of fd; a close after that would close a reused fd number
                # in another thread. Close only when still unowned.
                fd, path = tempfile.mkstemp(dir=dir, suffix=".py")
                fd_owned_by_fdopen = False
                try:
                    os.fchown(fd, _pw.pw_uid, _pw.pw_gid)
                    os.fchmod(fd, 0o644)  # the wrapper (uid 1000) reads it
                    with os.fdopen(fd, "w") as temp_file:
                        fd_owned_by_fdopen = True
                        temp_file.write(content)
                        temp_file.flush()
                except Exception:
                    if not fd_owned_by_fdopen:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
                    raise
                return path

            return await asyncio.to_thread(_write)

        # Sidecar packages (the /extra-packages read grant) are found
        # through the SERVER process's own PYTHONPATH: under -I the
        # interpreter ignores the env var, so the generated script
        # prepends those entries to sys.path explicitly. The values come
        # from this process's os.environ only — never from a stored or
        # app-supplied value.
        code = with_server_pythonpath(code)

        temp_file_path = await write_temp_file(exec_dir, code)

        # step 2: fchown exec_dir to letta AFTER the script is written
        # and owned. The dir was root 0700 during the write — no letta-uid
        # window onto the script.
        try:
            fd = await asyncio.to_thread(
                os.open, exec_dir, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
            )
            try:
                await asyncio.to_thread(os.fchown, fd, _pw.pw_uid, _pw.pw_gid)
            finally:
                await asyncio.to_thread(os.close, fd)
        except PermissionError as exc:
            raise RuntimeError(
                f"Cannot chown exec dir {exec_dir} to the sandbox uid (running "
                "unprivileged?). Refusing to run the tool with an unwritable exec dir."
            ) from exc

        # step 3: the traversal probe runs AFTER both chowns.
        await self._ensure_traversal(exec_dir, identity_mode)

        try:
            # Wait for venv preparation if started
            if venv_preparation_task:
                await venv_preparation_task

            # Determine the python executable and environment for the subprocess
            exec_env = env.copy()
            if use_venv:
                venv_path = str(os.path.join(sandbox_dir, landlock_config.venv_name))
                python_executable = find_python_executable(landlock_config)
                _log_interpreter_version_once(python_executable)
                exec_env["VIRTUAL_ENV"] = venv_path
                exec_env["PATH"] = os.path.join(venv_path, "bin") + ":" + exec_env["PATH"]
            else:
                python_executable = sys.executable
                _log_interpreter_version_once(python_executable)
                # PYTHONPATH is NOT copied into exec_env: -I would ignore
                # it anyway, and a stored/app value must never ride the
                # interpreter's search path. Sidecar packages are found
                # through the SERVER process's own PYTHONPATH, baked into
                # the tool script below (see the sys.path prologue).

            # Handle unwanted terminal behavior (the -u/-W work moved to
            # interpreter flags at exec; NO_COLOR/TERM stay env)
            exec_env.update(
                {
                    "NO_COLOR": "1",
                    "TERM": "dumb",
                    # v0.16.39: numpy/pandas imports wedge under
                    # the seccomp clone restriction because OpenBLAS starts
                    # thread pools at import time. Single-threaded BLAS
                    # avoids the pool spawn entirely.
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    # The sandboxed child must not configure file logging:
                    # letta.log's import-time dictConfig opens the logfile,
                    # which Landlock denies (writes outside the exec dir) —
                    # killing `import letta` before any tool code runs.
                    "LETTA_SANDBOXED_TOOL_EXECUTION": "1",
                }
            )

            # v0.16.38 review ruling): HOME and TMPDIR point at the
            # per-execution directory instead of the server's — libraries
            # that write ~/.cache or temp files get a writable location
            # inside the grant, and the tool never learns the server's home
            # path.
            exec_env["HOME"] = exec_dir
            exec_env["TMPDIR"] = exec_dir


            # Build wrapper config
            # Compute staging directory for file persistence (agent files)
            staging_write_paths = []
            agent_read_paths = []
            if self.agent_id:
                try:
                    from letta.settings import file_persistence_settings, settings
                    base = file_persistence_settings.agent_files_dir or os.path.join(str(settings.letta_dir), "agent_files")
                except Exception:
                    base = str(settings.letta_dir / "agent_files")
                staging_dir = os.path.join(base, self.agent_id, ".staging")
                # the shared helper creates the per-agent dir (leaf
                # mkdir, symlink refusal, fd checks, chown) BEFORE .staging
                # is made — the previous makedirs side-effect created the
                # parent as root (the report's entry).
                from letta.helpers.agent_files import ensure_agent_dir

                os.makedirs(base, exist_ok=True)  # the base must exist
                ensure_agent_dir(os.path.join(base, self.agent_id))
                # Ensure staging dir exists so Landlock can grant write access
                os.makedirs(staging_dir, exist_ok=True)
                # the staging dir itself gets the same fd-identity
                # check (lstat → open O_NOFOLLOW → fstat inode match).
                import stat as _stat_stg

                _lst_stg = os.lstat(staging_dir)
                if _stat_stg.S_ISLNK(_lst_stg.st_mode) or not _stat_stg.S_ISDIR(_lst_stg.st_mode):
                    raise ValueError(f"{staging_dir} is a symlink or not a directory — refusing")
                _fd_stg = os.open(staging_dir, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
                try:
                    _fst_stg = os.fstat(_fd_stg)
                    if not _stat_stg.S_ISDIR(_fst_stg.st_mode) or (_fst_stg.st_dev, _fst_stg.st_ino) != (_lst_stg.st_dev, _lst_stg.st_ino):
                        raise ValueError(f"{staging_dir} changed between lstat and open — refusing")
                finally:
                    os.close(_fd_stg)
                # v0.16.41: the sandbox uid writes here; the
                # promotion (server-side, root) still reads it after the
                # run. Chown failure = refusal (same rule as exec_dir).
                import pwd as _pwd

                try:
                    _pw = _pwd.getpwnam("letta")
                    os.chown(staging_dir, _pw.pw_uid, _pw.pw_gid)
                except KeyError as exc:
                    raise RuntimeError(
                        "Sandbox uid unavailable (staging chown): the 'letta' user "
                        "does not exist. Refusing"
                    ) from exc
                except PermissionError:
                    # Staging is optional (file-persistence tools only): a
                    # permission failure means no staging WRITE grant, but
                    # the tool can still run without file persistence. Log
                    # loudly and continue WITHOUT granting staging.
                    logger.warning(
                        f"Cannot chown staging dir {staging_dir} to the sandbox uid; "
                        "file-persistence staging will be unavailable for this agent"
                    )
                staging_write_paths = [staging_dir] if os.stat(staging_dir).st_uid == _pw.pw_uid else []
                # file_read/file_list need READ access to the agent's promoted
                # files dir (without this, Path.exists() swallows the Landlock
                # EACCES as False and the tools silently return empty/missing)
                agent_read_paths = [os.path.join(base, self.agent_id)]

            wrapper_config = {
                # read/write grants go to THIS execution's temp dir
                # only — the shared sandbox_dir is no longer granted at all,
                # so concurrent executions cannot read each other's scripts.
                # The venv gets read+execute on its own path (not the sandbox
                # root), so tool code can't plant modules in site-packages.
                "allowed_read_paths": (
                    landlock_config.allowed_read_paths
                    + [exec_dir]
                    + agent_read_paths
                    + ([venv_path] if use_venv else [])
                ),
                "allowed_write_paths": (
                    landlock_config.allowed_write_paths
                    + [exec_dir]
                    + staging_write_paths
                ),
                "allowed_execute_paths": (
                    landlock_config.allowed_execute_paths
                    + ([venv_path] if use_venv else [])
                ),
                "allow_tcp_connect": landlock_config.allow_tcp_connect,
                "allowed_tcp_connect_ports": landlock_config.allowed_tcp_connect_ports,
                "allow_tcp_bind": landlock_config.allow_tcp_bind,
                "blocked_syscalls": landlock_config.blocked_syscalls,
                "block_fork": landlock_config.block_fork,
            }

            # rlimits (operator settings, shown in admin posture) ride the
            # wrapper config: the wrapper sets them unprivileged before
            # exec, in every identity mode. RLIMIT_CPU is the tool timeout
            # plus a grace margin — the kernel kills CPU-bound tools even
            # if the wall-clock timeout handling is delayed.
            from letta.settings import tool_settings as _rl_ts

            wrapper_config["rlimit_core"] = _rl_ts.tool_rlimit_core
            wrapper_config["rlimit_nofile"] = _rl_ts.tool_rlimit_nofile
            wrapper_config["rlimit_fsize"] = _rl_ts.tool_rlimit_fsize
            wrapper_config["rlimit_cpu_seconds"] = int(landlock_config.timeout) + int(_rl_ts.tool_rlimit_cpu_grace_seconds)
            # the address-space cap is opt-in: pass it whenever the
            # operator set it (the wrapper applies only non-None values)
            if _rl_ts.tool_rlimit_as_bytes:
                wrapper_config["rlimit_as_bytes"] = _rl_ts.tool_rlimit_as_bytes

            # Find wrapper binary
            wrapper_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..", "..", "bin", "letta_landlock_wrapper.py",
            )
            wrapper_path = os.path.normpath(wrapper_path)

            # Execute via wrapper
            return await self._execute_tool_subprocess(
                sbx_config=sbx_config,
                identity_mode=identity_mode,
                sandbox_pw=_pw,
                python_executable=python_executable,
                wrapper_path=wrapper_path,
                wrapper_config=wrapper_config,
                temp_file_path=temp_file_path,
                env=exec_env,
                cwd=exec_dir,
                timeout=landlock_config.timeout,
            )

        except Exception as e:
            logger.exception(f"Executing tool {self.tool_name} in Landlock sandbox has an unexpected error: {e}")
            logger.debug(f"Auto-generated code for debugging:\n\n{code}")
            raise e
        finally:
            from letta.settings import settings

            if not settings.debug:
                await asyncio.to_thread(os.remove, temp_file_path)
                await asyncio.to_thread(shutil.rmtree, exec_dir, True)

    async def _traversal_probe(self, exec_dir: str, identity_mode: str = "root") -> None:
        """Prove the sandbox uid can traverse to (and read
        from) the exec dir. A named RuntimeError (with the migration
        instruction) on failure; silent pass on success. setpriv absence
        (macOS dev) also passes — the container always has it.

        the original `await asyncio.to_thread(open, _probe, "w").close()`
        was `await (coroutine.close())` — the coroutine was closed without
        running (TypeError: NoneType can't be awaited), the probe file was
        never created, and the finally's os.remove raised FileNotFoundError
        from OUTSIDE the except clauses. Reproduced and fixed with a lambda
        (the whole open/close runs INSIDE the thread)."""
        import contextlib
        import pwd as _pwd
        import subprocess as _sp

        try:
            _pw = _pwd.getpwnam("letta")
        except KeyError:
            return  # the named refusal fires later in the exec path
        _probe = os.path.join(exec_dir, ".uid_probe")
        try:
            await asyncio.to_thread(lambda: open(_probe, "w").close())
            if identity_mode == "reduced":
                # The server IS the sandbox uid: there is no identity switch
                # to test. Check access as itself — open+read the probe file
                # directly. NO setpriv (its --clear-groups setgroups call
                # needs CAP_SETGID and fails even for a non-root user's own
                # uid). NOTE: a missing/unreadable probe file here raises —
                # it is NOT swallowed (the FileNotFoundError handler below
                # is scoped to the setpriv spawn in the root branch).
                def _read_probe_as_self():
                    with open(_probe, "r") as _fh:
                        _fh.read(1)

                await asyncio.to_thread(_read_probe_as_self)
            else:
                await asyncio.to_thread(os.chown, _probe, _pw.pw_uid, _pw.pw_gid)
                try:
                    _r = await asyncio.to_thread(
                        _sp.run,
                        ["setpriv", "--reuid", str(_pw.pw_uid), "--regid", str(_pw.pw_gid),
                         "--clear-groups", "cat", _probe],
                        stdout=_sp.PIPE,
                        stderr=_sp.PIPE,
                    )
                except FileNotFoundError:
                    return  # setpriv absent (macOS dev) — only the spawn is tolerant
                if _r.returncode != 0:
                    raise PermissionError(_r.stderr.decode()[:200] if _r.stderr else "traversal failed")
        except PermissionError as exc:
            raise RuntimeError(
                "Sandbox exec directory is unreachable by the sandbox uid (an old "
                "/root/.letta volume mount? /root is mode 700 — the sandbox uid cannot "
                "traverse it). Move the volume to /data/letta per the startup banner; "
                f"tool execution is disabled until then. Detail: {exc}"
            ) from exc
        finally:
            # tolerant removal — if the probe file was never created
            # (the binding bug, or an early failure), don't raise from the
            # finally and mask the real error.
            with contextlib.suppress(FileNotFoundError):
                await asyncio.to_thread(os.remove, _probe)

    async def _ensure_traversal(self, exec_dir: str, identity_mode: str = "root") -> None:
        """: the cache gate lives HERE, not at the call
        site, so tests exercise the real logic instead of a copied if.
        CLASS-level cache — the executor builds a new sandbox per tool
        call, so an instance flag would re-run the probe (setpriv+cat)
        every call. Only the PASS is cached: a failing probe keeps
        raising the named error on every call (visible, actionable)."""
        if not AsyncToolSandboxLandlock._traversal_probe_passed:
            await self._traversal_probe(exec_dir, identity_mode)
            AsyncToolSandboxLandlock._traversal_probe_passed = True

    async def _prepare_venv(self, landlock_config, venv_path: str, env: Dict[str, str]):
        """Prepare virtual environment asynchronously (in a background thread).

        pip/venv subprocesses NEVER get the tool
        execution env — it carries agent secrets, and it lacks HOME (pip would
        resolve ~ to the server user's home). build_pip_subprocess_env() is the
        allowlist env: no secrets, fresh temp HOME, PIP_* passthrough.
        """
        pip_env = build_pip_subprocess_env()
        if self.force_recreate_venv or not await asyncio.to_thread(os.path.isdir, venv_path):
            sandbox_dir = os.path.expanduser(landlock_config.sandbox_dir)
            log_event(name="start create_venv_for_landlock_sandbox", attributes={"venv_path": venv_path})
            await asyncio.to_thread(
                create_venv_for_local_sandbox,
                sandbox_dir_path=sandbox_dir,
                venv_path=venv_path,
                env=pip_env,
                force_recreate=self.force_recreate_venv,
            )
            log_event(name="finish create_venv_for_landlock_sandbox")

        if landlock_config.pip_requirements or (self.tool and self.tool.pip_requirements):
            log_event(
                name="start install_pip_requirements_for_landlock_sandbox",
                attributes={"landlock_config": landlock_config.model_dump_json()},
            )
            await asyncio.to_thread(
                install_pip_requirements_for_sandbox,
                landlock_config,
                upgrade=True,
                user_install_if_no_venv=False,
                env=pip_env,
                tool=self.tool,
            )
            log_event(
                name="finish install_pip_requirements_for_landlock_sandbox",
                attributes={"landlock_config": landlock_config.model_dump_json()},
            )

    async def _execute_tool_subprocess(
        self,
        sbx_config,
        identity_mode: str,
        sandbox_pw,
        python_executable: str,
        wrapper_path: str,
        wrapper_config: dict,
        temp_file_path: str,
        env: Dict[str, str],
        cwd: str,
        timeout: int,
    ) -> ToolExecutionResult:
        """Execute user code in a Landlock sandbox subprocess.

        Launches the wrapper script which applies Landlock + seccomp
        restrictions, then execs the tool script. Uses close_fds=True
        to prevent FD leakage to the sandboxed code.
        """
        # fail closed on an unknown mode: the exec stage trusts the
        # decision passed in, so a future caller passing a wrong value
        # must not silently run tools with no switch and no marker
        if identity_mode not in ("root", "reduced"):
            from letta.services.helpers.tool_execution_helper import SandboxRefusalError

            raise SandboxRefusalError(
                f"Unknown sandbox identity mode {identity_mode!r}: refusing to "
                "run tools. This is an internal error (the mode comes from "
                "decide_server_identity), not an operator configuration issue."
            )
        stdout_text = ""
        try:
            log_event(name="start landlock subprocess")

            # Launch wrapper via asyncio.create_subprocess_exec with close_fds=True
            # The wrapper applies Landlock + seccomp, then execs the tool script.
            #
            # v0.16.41 + ): a ROOT server launches the
            # sandbox subprocess as the non-root `letta` uid (1000) via
            # user=/group=/extra_groups — applied in C after fork
            # (thread-safe; preexec_fn ran Python between fork and exec,
            # unsafe with the parent's asyncio threads — );
            # extra_groups=[] also drops the server's supplementary groups
            # (root's gid-0 membership kept 640 root:root secrets
            # group-readable — ). The server stays root (it owns the
            # Postgres socket dir, the venv, the data). The sandboxed code
            # cannot: read the server's /proc environ, reach the datastore
            # socket dirs, or chmod/chown/truncate server-owned files. A
            # NON-ROOT server passes no switch at all (the switch needs
            # CAP_SETGID/CAP_SETUID; extra_groups=[] alone fails with
            # PermissionError Errno 1): the tool then runs as the server's
            # own identity — the same-uid gate above governs exactly that
            # case (refusal unless the reduced-isolation opt-in).
            #
            # REFUSE, don't fall back — the ONE identity decision was
            # made in run() (before any write) and passed in: one execution
            # sees one answer even if the environment changes in between.
            pw = sandbox_pw
            sandbox_uid, sandbox_gid = pw.pw_uid, pw.pw_gid
            reduced_isolation = identity_mode == "reduced"
            if reduced_isolation:
                # Opted in (the decision refuses otherwise): proceed on the
                # same uid; the marker is applied to the wrapper config
                # below, and the mode is logged once per process so it is
                # visible in server logs.
                global _reduced_isolation_warned
                if not _reduced_isolation_warned:
                    logger.warning(
                        "Tool executions are running WITHOUT uid separation from "
                        "the server (LETTA_SANDBOX_REDUCED_ISOLATION opt-in): the "
                        "reduced-isolation mode is active."
                    )
                    _reduced_isolation_warned = True

            # (.41): the wrapper runs BEFORE Landlock and seccomp are
            # applied, so nothing a tool's configuration can set may reach
            # it. The tool env (sandbox/agent/runtime layers: LD_PRELOAD,
            # PYTHONPATH, LETTA_ALLOW_UNSANDBOXED, ...) previously became the
            # wrapper's own environment — a preloaded library or a shadowing
            # module ran as the sandbox uid with no sandbox. Now:
            #   - the wrapper gets a fixed, server-built environment
            #     (an allowlist, not a denylist);
            #   - its interpreter runs with -I (no PYTHON* variables, no user
            #     site, no script dir on sys.path);
            #   - the tool env is sent on the wrapper's stdin and applied
            #     only at execve, after both restrictions are in place;
            #   - the unsandboxed opt-in comes from the SERVER environment
            #     through the config, never from the tool env.
            # accept the same values as the LOCAL executor and /health
            # ("1", "true", "yes"); the wrapper sees only "true" or "".
            _opt_in = os.environ.get("LETTA_ALLOW_UNSANDBOXED", "").strip().lower() in ("1", "true", "yes")
            # v0.16.42: the Landlock ABI 1-2 opt-in, from the server environment too.
            _weak_abi = os.environ.get("LETTA_ALLOW_LANDLOCK_ABI_BELOW_3", "").strip().lower() in ("1", "true", "yes")
            wrapper_config = dict(
                wrapper_config,
                env_from_stdin=True,
                allow_unsandboxed="true" if _opt_in else "",
                allow_landlock_abi_below_3="true" if _weak_abi else "",
                reduced_isolation="true" if reduced_isolation else "",
            )
            wrapper_env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "HOME": cwd,
                "TMPDIR": cwd,
                "NO_COLOR": "1",
                "TERM": "dumb",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "LETTA_SANDBOXED_TOOL_EXECUTION": "1",
            }
            for _k in ("LANG", "LC_ALL", "LC_CTYPE"):
                if _k in os.environ:
                    wrapper_env[_k] = os.environ[_k]
            tool_env_payload = json.dumps(dict(env)).encode("utf-8")

            # The uid switch (user=/group=/extra_groups=[]) needs
            # CAP_SETGID/CAP_SETUID: a ROOT server (identity_mode == "root")
            # has them and drops to the sandbox identity. A REDUCED server
            # passes NO switch: its process already runs as the identity
            # the tool gets (any other non-root uid was refused by the
            # decision before this point).
            if identity_mode == "root":  # the switch applies only from a root server
                _exec_switch_kwargs = {
                    "user": sandbox_uid,
                    "group": sandbox_gid,
                    "extra_groups": [],  # no supplementary groups (esp. gid 0)
                }
            else:
                _exec_switch_kwargs = {}

            # (.41 security re-review): the wrapper ALWAYS runs on the
            # server's own interpreter (root-owned, letta installed). In venv
            # mode `python_executable` is the tool venv's python, whose
            # site-packages is filled from tool pip_requirements: its .pth
            # files run and its packages import even under -I, i.e. before
            # Landlock and seccomp. The venv python is exec'd only as the
            # tool interpreter, after both restrictions (argv after "--").
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                wrapper_path,
                "--config", json.dumps(wrapper_config),
                "--",
                # -P (Python 3.11+): the script's directory is NOT prepended
                # to sys.path. Combined with the per-exec temp dir this
                # closes the module-hijack hole: a tool writing json.py
                # next to its script can no longer shadow the real module for
                # itself or anyone else. Pre-3.11 interpreters reject the
                # flag and fail loudly (fail-closed, consistent with the
                # wrapper's ABI gate). Container Python is 3.11 (Dockerfile:
                # uv --python 3.11). NOTE: interpreter flags go AFTER the
                # executable — the wrapper's argv layout is
                # `-- <python> <script> [args...]`; a flag in the executable
                # slot is exec'd as a path (v0.16.37 rig catch: every
                # sandboxed tool died with FileNotFoundError).
                python_executable,
                "-I",
                "-u",
                "-W",
                "ignore",
                temp_file_path,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=wrapper_env,
                cwd=cwd,
                close_fds=True,  # CRITICAL: prevent FD leakage
                **_exec_switch_kwargs,
            )

            # The tool env goes to the wrapper's stdin before execve; the
            # capped reader bounds each captured stream (a runaway tool
            # cannot buffer unboundedly in the server's memory).
            process.stdin.write(tool_env_payload)
            await process.stdin.drain()
            process.stdin.close()
            try:
                from letta.services.tool_sandbox.output_limits import communicate_capped
                from letta.settings import tool_settings as _ts

                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    communicate_capped(process, _ts.tool_output_max_stream_bytes), timeout=timeout
                )
            except asyncio.TimeoutError:
                # Terminate the process on timeout
                if process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=5)
                    except asyncio.TimeoutError:
                        process.kill()

                raise TimeoutError(
                    f"Executing tool {self.tool_name} timed out after {timeout} seconds."
                )

            stderr = stderr_bytes.decode("utf-8") if stderr_bytes else ""
            log_event(name="finish landlock subprocess")

            # Parse markers to isolate the function result (same protocol as Local sandbox)
            func_result_bytes, stdout_text = self.parse_out_function_results_markers(stdout_bytes)
            func_return, agent_state = parse_stdout_best_effort(func_result_bytes)

            if process.returncode != 0 and func_return is None:
                exception_name, msg = parse_stderr_error_msg(stderr)
                func_return = get_friendly_error_msg(
                    function_name=self.tool_name,
                    exception_name=exception_name,
                    exception_message=msg,
                )

            return ToolExecutionResult(
                func_return=func_return,
                agent_state=agent_state,
                stdout=[stdout_text] if stdout_text else [],
                stderr=[stderr] if stderr else [],
                status="success" if process.returncode == 0 else "error",
                sandbox_config_fingerprint=sbx_config.fingerprint(),
            )

        except (TimeoutError, Exception) as e:
            if isinstance(e, TimeoutError):
                raise e

            logger.exception(f"Landlock subprocess execution for tool {self.tool_name} encountered an error: {e}")
            func_return = get_friendly_error_msg(
                function_name=self.tool_name,
                exception_name=type(e).__name__,
                exception_message=str(e),
            )
            return ToolExecutionResult(
                func_return=func_return,
                agent_state=None,
                stdout=[stdout_text],
                stderr=[str(e)],
                status="error",
                sandbox_config_fingerprint=sbx_config.fingerprint(),
            )

    def parse_out_function_results_markers(self, data: bytes) -> tuple[bytes, str]:
        """Parse the function results out of the stdout using special markers.

        Same protocol as AsyncToolSandboxLocal.
        """
        pos = data.find(self.LOCAL_SANDBOX_RESULT_START_MARKER)
        if pos < 0:
            return b"", data.decode("utf-8") if data else ""

        DATA_LENGTH_INDICATOR = 4
        CHECKSUM_LENGTH = 32
        pos_start = pos + len(self.LOCAL_SANDBOX_RESULT_START_MARKER)
        checksum_start = pos_start + DATA_LENGTH_INDICATOR
        message_start = checksum_start + CHECKSUM_LENGTH

        message_len = struct.unpack(">I", data[pos_start:checksum_start])[0]
        checksum = data[checksum_start:message_start]
        message_data = data[message_start : message_start + message_len]
        actual_checksum = hashlib.md5(message_data).hexdigest().encode("ascii")
        if actual_checksum == checksum:
            remainder = data[:pos] + data[message_start + message_len :]
            return message_data, (remainder.decode("utf-8") if remainder else "")
        raise Exception("Function ran, but output is corrupted.")
