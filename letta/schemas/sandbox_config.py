import hashlib
import json
import os
from typing import Any, Dict, List, Literal, Optional, Union, ClassVar

from pydantic import BaseModel, Field, field_validator, model_validator

from letta.constants import LETTA_TOOL_EXECUTION_DIR, MODAL_DEFAULT_TIMEOUT
from letta.schemas.agent import AgentState
from letta.schemas.enums import PrimitiveType, SandboxType
from letta.schemas.letta_base import LettaBase, OrmMetadataBase
from letta.schemas.pip_requirement import PipRequirement
from letta.services.tool_sandbox.net_ports import (
    DEFAULT_TCP_CONNECT_PORTS,
    ENV_VAR as TCP_CONNECT_PORTS_ENV,
    check_within_operator_ports,
    operator_connect_ports,
    parse_ports,
    validate_connect_ports,
)
from letta.settings import tool_settings

# Sandbox Config


# UPG-1 (v0.16.41): v0.16.40.1 persisted the DEFAULT sandbox_dir into the
# sandbox_config row as ~/.letta/tool_execution_dir (/root/.letta/... in the
# container; /root is mode 700, so the sandbox uid cannot traverse it). .41
# moved LETTA_DIR to /data/letta, but the stored row kept the old default, so
# after the documented migration every tool call hit the traversal refusal.
# A stored value that is EXACTLY the legacy default (any spelling: ~, trailing
# slash) is treated as unset and resolves to the current default; every other
# stored path is the operator's choice and is kept. When the current default
# IS the legacy path (the old-layout banner boot) nothing changes, so the
# named refusal still fires there.
def _resolve_sandbox_dir(stored: Optional[str]) -> str:
    current = tool_settings.tool_exec_dir or LETTA_TOOL_EXECUTION_DIR
    if stored is None:
        return current
    legacy = os.path.normpath(os.path.join(os.path.expanduser("~"), ".letta", "tool_execution_dir"))
    if os.path.normpath(os.path.expanduser(stored)) == legacy:
        return current
    return stored


class SandboxRunResult(BaseModel):
    func_return: Optional[Any] = Field(None, description="The function return object")
    agent_state: Optional[AgentState] = Field(None, description="The agent state")
    stdout: Optional[List[str]] = Field(None, description="Captured stdout (e.g. prints, logs) from the function invocation")
    stderr: Optional[List[str]] = Field(None, description="Captured stderr from the function invocation")
    status: Literal["success", "error"] = Field(..., description="The status of the tool execution and return object")
    sandbox_config_fingerprint: str = Field(None, description="The fingerprint of the config for the sandbox")


class LocalSandboxConfig(BaseModel):
    sandbox_dir: Optional[str] = Field(None, description="Directory for the sandbox environment.")
    use_venv: bool = Field(False, description="Whether or not to use the venv, or run directly in the same run loop.")
    venv_name: str = Field(
        "venv",
        description="The name for the venv in the sandbox directory. We first search for an existing venv with this name, otherwise, we make it from the requirements.txt.",
    )
    pip_requirements: List[PipRequirement] = Field(
        default_factory=list,
        description="List of pip packages to install with mandatory name and optional version following semantic versioning. This only is considered when use_venv is True.",
    )

    @property
    def type(self) -> "SandboxType":
        return SandboxType.LOCAL

    @model_validator(mode="before")
    @classmethod
    def set_default_sandbox_dir(cls, data):
        # If `data` is not a dict (e.g., it's another Pydantic model), just return it
        if not isinstance(data, dict):
            return data

        data["sandbox_dir"] = _resolve_sandbox_dir(data.get("sandbox_dir"))  # UPG-1

        return data


class E2BSandboxConfig(BaseModel):
    timeout: int = Field(5 * 60, description="Time limit for the sandbox (in seconds).")
    template: Optional[str] = Field(None, description="The E2B template id (docker image).")
    pip_requirements: Optional[List[str]] = Field(None, description="A list of pip packages to install on the E2B Sandbox")

    @property
    def type(self) -> "SandboxType":
        return SandboxType.E2B

    @model_validator(mode="before")
    @classmethod
    def set_default_template(cls, data: dict):
        """
        Assign a default template value if the template field is not provided.
        """
        # If `data` is not a dict (e.g., it's another Pydantic model), just return it
        if not isinstance(data, dict):
            return data

        if data.get("template") is None:
            data["template"] = tool_settings.e2b_sandbox_template_id
        return data


class ModalSandboxConfig(BaseModel):
    timeout: int = Field(MODAL_DEFAULT_TIMEOUT, description="Time limit for the sandbox (in seconds).")
    pip_requirements: list[str] | None = Field(None, description="A list of pip packages to install in the Modal sandbox")
    npm_requirements: list[str] | None = Field(None, description="A list of npm packages to install in the Modal sandbox")
    language: Literal["python", "typescript"] = "python"

    @property
    def type(self) -> "SandboxType":
        return SandboxType.MODAL


class LandlockSandboxConfig(BaseModel):
    """Configuration for Landlock + seccomp-BPF sandbox.

    Provides kernel-level filesystem and network isolation
    for tool execution subprocesses. Works inside Docker
    Desktop containers with zero extra flags.

    CRITICAL: The wrapper handles ALL Landlock access rights for the
    detected ABI version. Any right NOT included in handled_access_fs
    is ALLOWED by default. The wrapper ensures no right is silently
    allowed by omission.
    """
    # Filesystem access
    allowed_read_paths: List[str] = Field(
        default_factory=lambda: ["/usr", "/lib", "/lib64", "/etc", "/app", "/extra-packages"],
        description="Paths allowed for read access (recursively). Includes /app for the Python venv and /extra-packages for pip-sidecar packages. v0.16.38 (L-2): /data/config removed — config belongs in the sandbox env-var channel, not a granted read path.",
    )
    allowed_write_paths: List[str] = Field(
        default_factory=lambda: [],  # Set dynamically from tool_exec_dir
        description="Paths allowed for write access (recursively).",
    )
    allowed_execute_paths: List[str] = Field(
        default_factory=lambda: ["/usr/bin", "/usr/local/bin", "/lib", "/app/.venv/bin"],
        description="Paths allowed for execution (recursively). /lib must be included for the ELF dynamic linker (ld-linux-aarch64.so.1 on ARM, ld-linux-x86-64.so.2 on x86_64). /app/.venv/bin for the Python venv executable.",
    )

    # Network access (ABI v4+, kernel 6.7+)
    allow_tcp_connect: bool = Field(
        False,
        description="Allow outbound TCP connections. Default: deny. Must be explicitly enabled for tools that call external APIs. Requires Landlock ABI >= 4. NOTE: also controls seccomp network syscall filtering — if False, network syscalls are blocked even when Landlock net rules are unavailable.",
    )
    allow_tcp_bind: bool = Field(
        False,
        description="Allow TCP bind (listen). Default: deny. Requires Landlock ABI >= 4.",
    )
    allowed_tcp_connect_ports: List[int] = Field(
        default_factory=lambda: list(DEFAULT_TCP_CONNECT_PORTS),
        description=(
            "TCP ports a network-enabled tool may connect to, on any address (v0.16.42 P3-0). The operator's list "
            "applies: LETTA_LANDLOCK_TCP_CONNECT_PORTS (comma-separated), or the default 53, 80, 443 (53 because the "
            "sandbox resolves hostnames over TCP). A config may narrow that list, not add to it; a config that lists "
            "exactly the operator's ports is stored without them and follows later changes. The container's own "
            "services are refused: PostgreSQL (5432), Redis (6379), the server API (8283, and PORT when set) and the "
            "OpenTelemetry collector (4317, 4318, 8888)."
        ),
    )

    # Syscall filtering (via libseccomp)
    # v0.16.41 (interim-4 G-1): MANDATORY set — always applied, NOT
    # user-replaceable. io_uring creates and connects sockets INSIDE the
    # kernel (IORING_OP_SOCKET/CONNECT) — seccomp never sees socket()/
    # connect() for those, so a network-enabled tool could reach the
    # Postgres socket or send UDP around the R-2 condition-2 filter.
    # blocked below for EVERY sandbox, network or not. The user list
    # (blocked_syscalls) is ADDITIVE on top of this set.
    mandatory_blocked_syscalls: ClassVar[List[str]] = [
        "ptrace", "mount", "umount2", "chroot",
        "pivot_root", "reboot", "swapon", "swapoff",
        "init_module", "finit_module", "delete_module",
        "kexec_load", "kexec_file_load",
        # io_uring family (G-1): socket creation/connect in-kernel bypass
        "io_uring_setup", "io_uring_enter", "io_uring_register",
    ]
    blocked_syscalls: List[str] = Field(
        default_factory=lambda: [],
        description=(
            "ADDITIONAL syscalls to block via seccomp-BPF, applied on top of "
            "the mandatory set (which includes the io_uring family and cannot "
            "be replaced by config)."
        ),
    )
    block_fork: bool = Field(
        True,
        description="Block fork/clone/clone3/vfork after sandbox setup to prevent resource exhaustion.",
    )

    # Subprocess settings (inherited from LocalSandboxConfig)
    sandbox_dir: Optional[str] = Field(None, description="Directory for the sandbox environment. NOT /tmp (some deployments mount /tmp as a 64MB tmpfs).")
    use_venv: bool = Field(False)
    venv_name: str = Field("venv")
    pip_requirements: List[PipRequirement] = Field(default_factory=list)
    timeout: int = Field(180, description="Per-tool execution timeout in seconds.")

    @property
    def type(self) -> "SandboxType":
        return SandboxType.LANDLOCK

    @model_validator(mode="before")
    @classmethod
    def set_defaults_from_env(cls, data):
        if not isinstance(data, dict):
            return data
        # Sandbox dir (UPG-1: a stored legacy default resolves to the current one)
        data["sandbox_dir"] = _resolve_sandbox_dir(data.get("sandbox_dir"))
        # Network access: deny-by-default, but allow opt-in via env var.
        # This lets deployments (e.g. the orchestrator consumer) enable TCP for tools that call
        # external APIs without changing the secure default for all users.
        if "allow_tcp_connect" not in data:
            env_val = os.environ.get("LETTA_LANDLOCK_ALLOW_TCP_CONNECT", "").lower()
            if env_val in ("1", "true", "yes"):
                data["allow_tcp_connect"] = True
        # P3-0: the connect ports, from the env var when the config doesn't set them.
        if "allowed_tcp_connect_ports" not in data and os.environ.get(TCP_CONNECT_PORTS_ENV, "").strip():
            data["allowed_tcp_connect_ports"] = parse_ports(os.environ[TCP_CONNECT_PORTS_ENV])
        return data

    @field_validator("allowed_tcp_connect_ports", mode="before")
    @classmethod
    def _check_connect_ports(cls, ports):
        # Before coercion, so true/false or "443" can't pass as ports.
        if not isinstance(ports, (list, tuple)):
            raise ValueError("allowed_tcp_connect_ports must be a list of TCP ports")
        # F3 (independent security review L-1): any org user can write a sandbox config, so it may only
        # narrow the operator's list.
        return check_within_operator_ports(validate_connect_ports(list(ports)))


def sandbox_config_to_store(config, **dump_kwargs) -> dict:
    """The dict to persist for a sandbox config. A Landlock config whose connect ports are the operator's list
    is stored without them, so it follows LETTA_LANDLOCK_TCP_CONNECT_PORTS when that changes (independent
    adversarial review M-4: the auto-created default froze the ports it was created with)."""
    data = config.model_dump(exclude_none=True, **dump_kwargs)
    if isinstance(config, LandlockSandboxConfig) and data.get("allowed_tcp_connect_ports") == operator_connect_ports():
        data.pop("allowed_tcp_connect_ports")
    return data


class SandboxConfigBase(OrmMetadataBase):
    __id_prefix__ = PrimitiveType.SANDBOX_CONFIG.value


class SandboxConfig(SandboxConfigBase):
    id: str = SandboxConfigBase.generate_id_field()
    type: SandboxType = Field(None, description="The type of sandbox.")
    organization_id: Optional[str] = Field(None, description="The unique identifier of the organization associated with the sandbox.")
    config: Dict = Field(default_factory=lambda: {}, description="The JSON sandbox settings data.")

    def get_e2b_config(self) -> E2BSandboxConfig:
        config_dict = self.config.copy()
        config_dict["template"] = tool_settings.e2b_sandbox_template_id
        return E2BSandboxConfig(**config_dict)

    def get_local_config(self) -> LocalSandboxConfig:
        return LocalSandboxConfig(**self.config)

    def get_modal_config(self) -> ModalSandboxConfig:
        return ModalSandboxConfig(**self.config)

    def get_landlock_config(self) -> LandlockSandboxConfig:
        return LandlockSandboxConfig(**self.config)

    def fingerprint(self) -> str:
        # Only take into account type, org_id, and the config items
        # Canonicalize input data into JSON with sorted keys
        hash_input = json.dumps(
            {
                "type": self.type.value,
                "organization_id": self.organization_id,
                "config": self.config,
            },
            sort_keys=True,  # Ensure stable ordering
            separators=(",", ":"),  # Minimize serialization differences
        )

        # Compute SHA-256 hash
        hash_digest = hashlib.sha256(hash_input.encode("utf-8")).digest()

        # Convert the digest to an integer for compatibility with Python's hash requirements
        return str(int.from_bytes(hash_digest, byteorder="big"))


class SandboxConfigCreate(LettaBase):
    config: Union[LocalSandboxConfig, E2BSandboxConfig, ModalSandboxConfig, LandlockSandboxConfig] = Field(..., description="The configuration for the sandbox.")


class SandboxConfigUpdate(LettaBase):
    """Pydantic model for updating SandboxConfig fields."""

    config: Union[LocalSandboxConfig, E2BSandboxConfig, ModalSandboxConfig, LandlockSandboxConfig] = Field(
        None, description="The JSON configuration data for the sandbox."
    )
