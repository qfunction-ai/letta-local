import os
import platform
import re
import stat
import subprocess
import tempfile
import threading
import venv
from typing import TYPE_CHECKING, Dict, Optional

from datamodel_code_generator import DataModelType, PythonVersion
from datamodel_code_generator.model import get_data_model_types
from datamodel_code_generator.parser.jsonschema import JsonSchemaParser

from letta.log import get_logger
from letta.schemas.sandbox_config import LocalSandboxConfig

if TYPE_CHECKING:
    from letta.schemas.tool import Tool

logger = get_logger(__name__)


# (v0.16.39): pip/venv subprocesses run in the SERVER process, outside
# Landlock/seccomp. They never get a copy of the server environment — only
# what pip itself needs. Server secrets (LETTA_SERVER_PASSWORD, pg URI,
# encryption key) must never reach a package's build/setup code.
PIP_ENV_BASE_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)

# (Part B re-check): one pip home per SERVER PROCESS, not per call.
# build_pip_subprocess_env() used to mkdtemp() per invocation and nothing
# removed it — one orphaned temp dir (plus an unreusable pip cache) per
# sandboxed tool run. A process-lifetime 0700 home with a persistent cache
# dir bounds it to one directory and lets wheel downloads be reused.
_pip_home_lock = threading.Lock()
_pip_home: Optional[str] = None


def _get_pip_home() -> str:
    """Process-lifetime HOME for pip subprocesses. Created once, mode
    0700 (mkdtemp default), with a .cache dir so pip reuses downloaded wheels
    across installs. Never the server user's home; never per-call."""
    global _pip_home
    with _pip_home_lock:
        if _pip_home is None:
            home = tempfile.mkdtemp(prefix="letta-pip-home-")
            os.makedirs(os.path.join(home, ".cache"), exist_ok=True)
            assert stat.S_IMODE(os.stat(home).st_mode) == 0o700  # mkdtemp guarantee; fail loud if a platform breaks it
            _pip_home = home
        return _pip_home


def build_pip_subprocess_env() -> Dict[str, str]:
    """Minimal environment for pip/venv subprocesses.

    Allowlist only — never os.environ.copy(). HOME is a fresh temp dir so
    package code cannot read server-user files (~/.pip config, credentials).
    PIP_* variables pass through so operators can configure indexes/proxies.
    """
    env: Dict[str, str] = {k: os.environ[k] for k in PIP_ENV_BASE_KEYS if k in os.environ}
    env.update({k: v for k, v in os.environ.items() if k.startswith("PIP_")})
    env["HOME"] = _get_pip_home()  # process-lifetime, not per-call
    return env


def find_python_executable(local_configs: LocalSandboxConfig) -> str:
    """
    Determines the Python executable path based on sandbox configuration and platform.
    Resolves any '~' (tilde) paths to absolute paths.

    Returns:
        str: Full path to the Python binary.
    """
    sandbox_dir = os.path.expanduser(local_configs.sandbox_dir)  # Expand tilde

    if not local_configs.use_venv:
        return "python.exe" if platform.system().lower().startswith("win") else "python3"

    venv_path = os.path.join(sandbox_dir, local_configs.venv_name)
    python_exec = (
        os.path.join(venv_path, "Scripts", "python.exe")
        if platform.system().startswith("Win")
        else os.path.join(venv_path, "bin", "python3")
    )

    if not os.path.isfile(python_exec):
        raise FileNotFoundError(f"Python executable not found: {python_exec}. Ensure the virtual environment exists.")

    return python_exec


# PEP 508 project name (optionally with extras) and a PEP 440-shaped
# version string. Neither may start with "-".
_PIP_NAME_RE = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"  # project name
    r"(?:\[[A-Za-z0-9._-]+(?:,[A-Za-z0-9._-]+)*\])?"  # extras
    r"(?:(?:===|==|>=|<=|~=|!=|>|<)[A-Za-z0-9*][A-Za-z0-9.*+!_-]*(?:,(?:===|==|>=|<=|~=|!=|>|<)[A-Za-z0-9*][A-Za-z0-9.*+!_-]*)*)?"  # specifiers
)
_PIP_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.*+!_-]*")
# pip reads a requirement that ends in an archive extension as a LOCAL
# FILE in the working directory (pip's is_archive_file), and installs an
# sdist given that way even under --only-binary=:all:. Same list as pip's
# ARCHIVE_EXTENSIONS.
_PIP_ARCHIVE_SUFFIXES = (
    ".zip", ".whl", ".tar.bz2", ".tbz", ".tar.gz", ".tgz", ".tar",
    ".tar.xz", ".txz", ".tlz", ".tar.lz", ".tar.lzma",
)
# whitespace around operators, commas and brackets is normalised away
# ("pkg >= 1, < 2", "foo[bar, baz]"); whitespace anywhere else stays invalid.
_PIP_SPACE_RE = re.compile(r"\s*([<>=!~,\[\]])\s*")


# (the maintainer, 2026-11-29 22:21 PT): tool virtual environments are refused in
# v0.16.41. A tool venv installs pip packages as the server user (root in the
# single-container image), and the venv's own python then runs that code
# (e.g. a wheel's .pth file) outside the sandbox — on every tool call. Fail
# closed at every entry point (tool runs in both sandboxes, the
# recreate-venv route, the startup autoreload) until package installs run
# inside the sandbox.
TOOL_VENV_DISABLED_MESSAGE = (
    "use_venv is disabled in v0.16.41: tool virtual environments install pip packages as the "
    "server user, and a package could run code outside the sandbox. Set the sandbox config's "
    "use_venv to false (and unset the tool_exec_venv_name setting, env TOOL_EXEC_VENV_NAME); "
    "tools then run on the server's interpreter without per-tool pip requirements."
)


class ToolVenvDisabledError(RuntimeError):
    """raised wherever a tool venv would be created or used."""


class SandboxRefusalError(RuntimeError):
    """A sandbox security gate refused to run this tool call at all
    (the sandbox identity or uid gates, or the local-sandbox fail-closed
    opt-in). Carrying its own type lets the executor record the refusal
    as a tool_denied audit event with a fixed reason."""


def refuse_tool_venv(config) -> None:
    """fail closed when a sandbox config asks for a tool venv."""
    if getattr(config, "use_venv", False):
        raise ToolVenvDisabledError(TOOL_VENV_DISABLED_MESSAGE)


def run_subprocess(command: list, env: Optional[Dict[str, str]] = None, fail_msg: str = "Command failed"):
    """
    Helper to execute a subprocess with logging and error handling.

    Args:
        command (list): The command to run as a list of arguments.
        env (dict, optional): The environment variables to use for the process.
        fail_msg (str): The error message to log in case of failure.

    Raises:
        RuntimeError: If the subprocess execution fails.
    """
    logger.info(f"Running command: {' '.join(command)}")
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
        # the command's stdout may carry content, so it is NOT logged:
        # only the shape of the outcome is
        logger.info("Command successful")
        return result.stdout
    except subprocess.CalledProcessError as e:
        # the command's stdout and stderr may carry its output, so
        # they are NOT logged: the failure is logged, the output is
        # not.
        #
        # Nor does the stderr go into the RAISED exception: the
        # exception's message is logged wherever it is caught, so the
        # command's output would reach the log that way. The exit
        # code is enough to say what happened.
        logger.error(f"{fail_msg}")
        raise RuntimeError(f"{fail_msg} (exit code {e.returncode})") from e
    except Exception as e:
        # the exception's message may carry the command's output, so
        # only its TYPE is logged and raised
        logger.error(f"{fail_msg}: {type(e).__name__}")
        raise RuntimeError(f"{fail_msg}: {type(e).__name__}")


def ensure_pip_is_up_to_date(python_exec: str, env: Optional[Dict[str, str]] = None):
    """
    Ensures pip, setuptools, and wheel are up to date before installing any other dependencies.

    Args:
        python_exec (str): Path to the Python executable to use.
        env (dict, optional): Environment variables to pass to subprocess.
    """
    run_subprocess(
        # wheel-only here too — this is a pip install path like any other
        [python_exec, "-m", "pip", "install", "--only-binary=:all:", "--upgrade", "pip", "setuptools", "wheel"],
        env=env,
        fail_msg="Failed to upgrade pip, setuptools, and wheel.",
    )


def install_pip_requirements_for_sandbox(
    local_configs: LocalSandboxConfig,
    upgrade: bool = True,
    user_install_if_no_venv: bool = False,
    env: Optional[Dict[str, str]] = None,
    tool: Optional["Tool"] = None,
):
    """
    Installs the specified pip requirements inside the correct environment (venv or system).
    Installs both sandbox-level and tool-specific pip requirements.
    """
    sandbox_dir = os.path.expanduser(local_configs.sandbox_dir)  # Expand tilde
    local_configs.sandbox_dir = sandbox_dir  # Update the object to store the absolute path

    python_exec = find_python_executable(local_configs)

    # If using a virtual environment, upgrade pip before installing dependencies.
    if local_configs.use_venv:
        ensure_pip_is_up_to_date(python_exec, env=env)

    # (.41 security re-review): every requirement string is validated
    # before it reaches pip's argv. An unvalidated name such as
    # "--no-binary=:all:" or "--index-url=..." was parsed by pip as an
    # OPTION (re-enabling sdist builds, which run setup code as the server
    # user, or switching the package index). Refuse with a named error.
    def _checked(name: str, version: Optional[str]) -> str:
        if isinstance(name, str):
            name = _PIP_SPACE_RE.sub(r"\1", name.strip())
        if not isinstance(name, str) or not _PIP_NAME_RE.fullmatch(name):
            raise ValueError(f"Refusing pip requirement with an invalid package name: {name!r}")
        if isinstance(version, str):
            version = version.strip() or None  # "" means no version (as before)
        if version is not None and (not isinstance(version, str) or not _PIP_VERSION_RE.fullmatch(version)):
            raise ValueError(f"Refusing pip requirement {name!r} with an invalid version: {version!r}")
        requirement = f"{name}=={version}" if version else name
        # pip strips a trailing extras group before its own archive test
        # ("evil-1.0.tar.gz[x]" is still the local file evil-1.0.tar.gz)
        _bare = re.sub(r"\[[^\]]*\]$", "", requirement)
        if _bare.lower().endswith(_PIP_ARCHIVE_SUFFIXES):
            raise ValueError(
                f"Refusing pip requirement {requirement!r}: pip would read it as a local archive file"
            )
        return requirement

    # Collect all pip requirements
    all_packages = []

    # Add sandbox-level pip requirements
    if local_configs.pip_requirements:
        packages = [_checked(req.name, req.version) for req in local_configs.pip_requirements]
        all_packages.extend(packages)
        logger.debug(f"Added sandbox pip requirements: {packages}")

    # Add tool-specific pip requirements
    if tool and tool.pip_requirements:
        tool_packages = [_checked(req.name, req.version) for req in tool.pip_requirements]
        all_packages.extend(tool_packages)
        logger.debug(f"Added tool pip requirements for {tool.name}: {tool_packages}")

    if not all_packages:
        logger.debug("No pip requirements specified; skipping installation.")
        return

    # Construct pip install command
    pip_cmd = [python_exec, "-m", "pip", "install"]
    # (v0.16.39): wheels only. sdist installs run package build/setup
    # code as the server user, unsandboxed — a path around 's closure.
    # A package with no wheel for the platform fails with a clear message.
    pip_cmd.append("--only-binary=:all:")
    if upgrade:
        pip_cmd.append("--upgrade")
    if user_install_if_no_venv and not local_configs.use_venv:
        pip_cmd.append("--user")
    # "--" ends option parsing, so nothing after it is read as an option.
    pip_cmd.append("--")
    pip_cmd += all_packages

    # Enhanced error message for better debugging
    sandbox_packages = [f"{req.name}=={req.version}" if req.version else req.name for req in (local_configs.pip_requirements or [])]
    tool_packages = [str(req) for req in (tool.pip_requirements if tool and tool.pip_requirements else [])]

    error_details = []
    if sandbox_packages:
        error_details.append(f"sandbox requirements: {', '.join(sandbox_packages)}")
    if tool_packages:
        error_details.append(f"tool requirements: {', '.join(tool_packages)}")

    context = f" ({'; '.join(error_details)})" if error_details else ""
    fail_msg = f"Failed to install pip packages{context}. This may be due to package version incompatibility. Consider updating package versions or removing version constraints."

    run_subprocess(pip_cmd, env=env, fail_msg=fail_msg)


def create_venv_for_local_sandbox(sandbox_dir_path: str, venv_path: str, env: Dict[str, str], force_recreate: bool):
    """
    Creates a virtual environment for the sandbox. If force_recreate is True, deletes and recreates the venv.

    Args:
        sandbox_dir_path (str): Path to the sandbox directory.
        venv_path (str): Path to the virtual environment directory.
        env (dict): Environment variables to use.
        force_recreate (bool): If True, delete and recreate the virtual environment.
    """
    sandbox_dir_path = os.path.expanduser(sandbox_dir_path)
    venv_path = os.path.expanduser(venv_path)

    # If venv exists and force_recreate is True, delete it
    if force_recreate and os.path.isdir(venv_path):
        logger.warning(f"Force recreating virtual environment at: {venv_path}")
        import shutil

        shutil.rmtree(venv_path)

    # Create venv if it does not exist
    if not os.path.isdir(venv_path):
        logger.info(f"Creating new virtual environment at {venv_path}")
        venv.create(venv_path, with_pip=True)

    pip_path = os.path.join(venv_path, "bin", "pip")
    try:
        # Step 2: Upgrade pip
        logger.info("Upgrading pip in the virtual environment...")
        # (re-check nit): wheel-only here too — this is a pip install path;
        # "every pip path is wheel-only" means this one as well.
        subprocess.run([pip_path, "install", "--only-binary=:all:", "--upgrade", "pip"], env=env, check=True)

        # Step 3: Install packages from requirements.txt if available
        requirements_txt_path = os.path.join(sandbox_dir_path, "requirements.txt")
        if os.path.isfile(requirements_txt_path):
            logger.info(f"Installing packages from requirements file: {requirements_txt_path}")
            # wheels only on this path too — sdist installs run
            # package build code as the server user, unsandboxed.
            subprocess.run([pip_path, "install", "--only-binary=:all:", "-r", requirements_txt_path], env=env, check=True)
            logger.info("Successfully installed packages from requirements.txt")
        else:
            logger.warning("No requirements.txt file found. Skipping package installation.")

    except subprocess.CalledProcessError as e:
        logger.error(f"Error while setting up the virtual environment: {e}")
        raise RuntimeError(f"Failed to set up the virtual environment: {e}")


def add_imports_and_pydantic_schemas_for_args(args_json_schema: dict) -> str:
    data_model_types = get_data_model_types(DataModelType.PydanticV2BaseModel, target_python_version=PythonVersion.PY_311)
    parser = JsonSchemaParser(
        str(args_json_schema),
        data_model_type=data_model_types.data_model,
        data_model_root_type=data_model_types.root_model,
        data_model_field_type=data_model_types.field_model,
        data_type_manager_type=data_model_types.data_type_manager,
        dump_resolve_reference_action=data_model_types.dump_resolve_reference_action,
    )
    result = parser.parse()
    return result


def prepare_local_sandbox(
    local_cfg: LocalSandboxConfig,
    env: Dict[str, str],
    force_recreate: bool = False,
) -> None:
    """
    Ensure the sandbox virtual-env is freshly created and that
    requirements are installed.  Uses your existing helpers.
    """
    sandbox_dir = os.path.expanduser(local_cfg.sandbox_dir)
    venv_path = os.path.join(sandbox_dir, local_cfg.venv_name)

    create_venv_for_local_sandbox(
        sandbox_dir_path=sandbox_dir,
        venv_path=venv_path,
        env=env,
        force_recreate=force_recreate,
    )

    install_pip_requirements_for_sandbox(
        local_cfg,
        upgrade=True,
        user_install_if_no_venv=False,
        env=env,
    )
