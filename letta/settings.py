import logging
import os
from enum import Enum
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import quote

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load config file and apply to environment before settings are created
# This allows YAML config values to be picked up by pydantic-settings
from letta.config_file import apply_config_to_env
from letta.schemas.enums import SandboxType
from letta.services.summarizer.enums import SummarizationMode

apply_config_to_env()

logger = logging.getLogger(__name__)

# Define constants here to avoid circular import with letta.log
DEFAULT_WRAPPER_NAME = "chatml"
INNER_THOUGHTS_KWARG = "thinking"


class ToolSettings(BaseSettings):
    # Sandbox Configurations
    e2b_api_key: str | None = Field(default=None, description="API key for using E2B as a tool sandbox")
    e2b_sandbox_template_id: str | None = Field(default=None, description="Template ID for E2B Sandbox. Updated Manually.")

    modal_token_id: str | None = Field(default=None, description="Token id for using Modal as a tool sandbox")
    modal_token_secret: str | None = Field(default=None, description="Token secret for using Modal as a tool sandbox")

    # Search Providers
    tavily_api_key: str | None = Field(default=None, description="API key for using Tavily as a search provider.")
    exa_api_key: str | None = Field(default=None, description="API key for using Exa as a search provider.")

    # Local Sandbox configurations
    tool_exec_dir: Optional[str] = None
    tool_sandbox_timeout: float = 180
    tool_output_max_stream_bytes: int = Field(
        default=1 * 1024 * 1024,
        description="Maximum bytes captured per tool output stream (stdout/stderr). Past the cap the tool is killed.",
    )
    tool_rlimit_core: int = Field(default=0, description="Tool RLIMIT_CORE (bytes); 0 disables core dumps.")
    tool_rlimit_nofile: int = Field(default=256, description="Tool RLIMIT_NOFILE (open file descriptors).")
    tool_rlimit_fsize: int = Field(default=64 * 1024 * 1024, description="Tool RLIMIT_FSIZE (max written file size, bytes).")
    tool_rlimit_cpu_grace_seconds: int = Field(default=5, description="Grace added to the tool timeout for RLIMIT_CPU.")
    tool_rlimit_as_bytes: int = Field(default=0, description="Tool RLIMIT_AS (address space bytes); 0 = unset (opt-in).")
    tool_exec_venv_name: Optional[str] = None
    tool_exec_autoreload_venv: bool = True

    # MCP settings
    mcp_connect_to_server_timeout: float = 30.0
    mcp_list_tools_timeout: float = 30.0
    mcp_execute_tool_timeout: float = 60.0
    mcp_read_from_config: bool = False  # if False, will throw if attempting to read/write from file
    mcp_disable_stdio: bool = Field(
        default=True,
        description=(
            "Disable MCP stdio server type. When True (default), creating or connecting to "
            "MCP servers using stdio transport will fail. Stdio MCP servers spawn local "
            "processes, which is not suitable for multi-tenant or shared server deployments. "
            "Set to False for local or single-user deployments where stdio-based MCP servers "
            "are needed (e.g., running local tools via uvx or an absolute "
            "command; note the published image ships node but not npm, npx "
            "or corepack)."
        ),
    )

    @property
    def modal_sandbox_enabled(self) -> bool:
        """Check if Modal credentials are configured."""
        return bool(self.modal_token_id and self.modal_token_secret)

    @property
    def sandbox_type(self) -> SandboxType:
        """Default sandbox type based on available credentials and kernel features.

        Selection hierarchy: E2B -> Modal -> Landlock -> Local.
        Docker sandbox is removed (requires socket exposure).
        """
        if self.e2b_api_key:
            return SandboxType.E2B
        elif self.modal_sandbox_enabled:
            return SandboxType.MODAL
        elif self.landlock_available:
            return SandboxType.LANDLOCK
        else:
            return SandboxType.LOCAL

    @property
    def landlock_available(self) -> bool:
        """Check if Landlock LSM is available on this kernel.

        Cached after first check. Returns True if Landlock ABI >= 1.

        A detection FAILURE (WrongKernelError: the Landlock syscalls were
        rejected in a way that is not a plain not-available) is cached as
        the error itself and RE-RAISED on every use — a tool run must fail
        with the detection message rather than silently degrade to the
        LOCAL sandbox. Callers that only need a startup-time answer should
        catch WrongKernelError and show it; the startup report does exactly
        that (sandbox_report.startup_report catches and prints the
        failure), and the health/posture endpoints report it instead of
        500-ing.
        """
        if self._landlock_available_cache is not None:
            cached = self._landlock_available_cache
            # the Landlock module is imported lazily (it loads libc
            # through ctypes, and importing letta.settings must never do
            # that)
            from letta.services.tool_sandbox._landlock_ctypes import WrongKernelError

            if isinstance(cached, WrongKernelError):
                raise cached
            return cached
        # the Landlock module is imported LAZILY: it loads libc through
        # ctypes, and importing letta.settings must never load libc
        # (the module is imported on every host, including the ones
        # where the sandbox is not used at all - a Windows host, for
        # one).
        from letta.services.tool_sandbox._landlock_ctypes import WrongKernelError

        try:
            from letta.services.tool_sandbox._landlock_detect import detect_landlock_abi
            abi = detect_landlock_abi()
            self._landlock_available_cache = abi >= 1
        except WrongKernelError as exc:
            self._landlock_available_cache = exc
            raise
        return self._landlock_available_cache

    _landlock_available_cache: bool | None = None


class SummarizerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="letta_summarizer_", extra="ignore")

    # mode: SummarizationMode = SummarizationMode.STATIC_MESSAGE_BUFFER
    mode: SummarizationMode = SummarizationMode.PARTIAL_EVICT_MESSAGE_BUFFER
    message_buffer_limit: int = 60
    message_buffer_min: int = 15
    enable_summarization: bool = True
    max_summarization_retries: int = 3

    # partial evict summarizer percentage
    # eviction based on percentage of message count, not token count
    partial_evict_summarizer_percentage: float = 0.30

    # TODO(cliandy): the below settings are tied to old summarization and should be deprecated or moved
    # Controls if we should evict all messages
    # TODO: Can refactor this into an enum if we have a bunch of different kinds of summarizers
    evict_all_messages: bool = False

    # The maximum number of retries for the summarizer
    # If we reach this cutoff, it probably means that the summarizer is not compressing down the in-context messages any further
    # And we throw a fatal error
    max_summarizer_retries: int = 3

    # When to warn the model that a summarize command will happen soon
    # The amount of tokens before a system warning about upcoming truncation is sent to Letta
    memory_warning_threshold: float = 0.75

    # Whether to send the system memory warning message
    send_memory_warning_message: bool = False

    # The desired memory pressure to summarize down to
    desired_memory_token_pressure: float = 0.3

    # The number of messages at the end to keep
    # Even when summarizing, we may want to keep a handful of recent messages
    # These serve as in-context examples of how to use functions / what user messages look like
    keep_last_n_messages: int = 0


class ModelSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    global_max_context_window_limit: int = 128000

    auto_mode_enabled: bool = Field(
        default=False,
        description="Enable auto mode model handles (i.e. letta/auto, letta/auto-fast) in model listing",
    )

    inner_thoughts_kwarg: str | None = Field(default=INNER_THOUGHTS_KWARG, description="Key used for passing in inner thoughts.")

    # env_prefix='my_prefix_'

    # when we use /completions APIs (instead of /chat/completions), we need to specify a model wrapper
    # the "model wrapper" is responsible for prompt formatting and function calling parsing
    default_prompt_formatter: str = DEFAULT_WRAPPER_NAME

    # openai
    openai_api_key: Optional[str] = None
    openai_api_base: str = Field(
        default="https://api.openai.com/v1",
        # NOTE: We previously used OPENAI_API_BASE, but this was deprecated in favor of OPENAI_BASE_URL
        # preferred first, fallback second
        # env=["OPENAI_BASE_URL", "OPENAI_API_BASE"],  # pydantic-settings v2
        validation_alias=AliasChoices("OPENAI_BASE_URL", "OPENAI_API_BASE"),  # pydantic-settings v1
    )

    # openrouter
    openrouter_api_key: Optional[str] = None
    # Optional additional headers recommended by OpenRouter
    # See https://openrouter.ai/docs/quick-start for details
    openrouter_referer: Optional[str] = None  # e.g., your site URL
    openrouter_title: Optional[str] = None  # e.g., your app name
    openrouter_handle_base: Optional[str] = None

    # deepseek
    deepseek_api_key: Optional[str] = None

    # baseten
    baseten_api_key: Optional[str] = None

    # fireworks
    fireworks_api_key: Optional[str] = None
    fireworks_api_base: str = "https://api.fireworks.ai/inference/v1"

    # xAI / Grok
    xai_api_key: Optional[str] = None

    # Z.ai (ZhipuAI)
    zai_api_key: Optional[str] = None
    zai_base_url: str = "https://api.z.ai/api/paas/v4/"

    # groq
    groq_api_key: Optional[str] = None

    # minimax
    minimax_api_key: Optional[str] = None

    # Bedrock
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_default_region: str = "us-east-1"
    bedrock_anthropic_version: Optional[str] = "bedrock-2023-05-31"

    # anthropic
    anthropic_api_key: Optional[str] = None
    anthropic_max_retries: int = 3
    anthropic_sonnet_1m: bool = Field(
        default=False,
        description=(
            "Enable 1M-token context window for Claude Sonnet 4/4.5/4.6. When true, adds the"
            " 'context-1m-2025-08-07' beta to Anthropic requests and sets model context_window"
            " to 1,000,000 instead of 200,000. Note: This feature is in beta and not available"
            " to all orgs; once GA, this flag can be removed and behavior can default to on."
        ),
        alias="ANTHROPIC_SONNET_1M",
    )
    anthropic_opus_1m: bool = Field(
        default=False,
        description=(
            "Enable 1M-token context window for Claude Opus 4.6. When true, adds the"
            " 'context-1m-2025-08-07' beta to Anthropic requests and sets model context_window"
            " to 1,000,000 instead of 200,000. Note: This feature is in beta and not available"
            " to all orgs; once GA, this flag can be removed and behavior can default to on."
        ),
        alias="ANTHROPIC_OPUS_1M",
    )

    # ollama
    ollama_base_url: Optional[str] = None

    # azure
    azure_api_key: Optional[str] = None
    azure_base_url: Optional[str] = None
    # We provide a default here, since usually people will want to be on the latest API version.
    azure_api_version: Optional[str] = (
        "2024-09-01-preview"  # https://learn.microsoft.com/en-us/azure/ai-services/openai/api-version-deprecation
    )

    # google ai
    gemini_api_key: Optional[str] = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/"
    gemini_force_minimum_thinking_budget: bool = False
    gemini_max_retries: int = 5
    gemini_timeout_seconds: float = 600.0

    # google vertex
    google_cloud_project: Optional[str] = None
    google_cloud_location: Optional[str] = None

    # together
    together_api_key: Optional[str] = None

    # vLLM
    vllm_api_base: Optional[str] = None
    vllm_api_key: Optional[SecretStr] = None
    vllm_handle_base: Optional[str] = None
    # Names with commas, as vLLM lists its models. An agent's own settings can't overrule them.
    vllm_models_without_thinking_switch: str = ""  # these never get chat_template_kwargs
    vllm_models_without_thinking_level: str = ""  # these never get a level
    vllm_models_that_always_think: str = ""  # these can't stop, so "off" is sent as the level "low"
    vllm_models_without_kept_thinking: str = ""  # these don't get their thinking back between two tool calls
    vllm_word_streaming: bool = True  # answers word by word, for a caller that asks for them

    # SGLang
    sglang_api_base: Optional[str] = None
    sglang_handle_base: Optional[str] = None

    # lmstudio
    lmstudio_base_url: Optional[str] = None

    # localai
    localai_base_url: Optional[str] = None

    # llama.cpp server
    llamacpp_base_url: Optional[str] = None

    # llamafile
    llamafile_base_url: Optional[str] = None

    # MLX-LM server
    mlx_base_url: Optional[str] = None

    # generic OpenAI-compatible endpoint
    openai_compatible_base_url: Optional[str] = None

    # openllm
    openllm_auth_type: Optional[str] = None
    openllm_api_key: Optional[str] = None


env_cors_origins = os.getenv("ACCEPTABLE_ORIGINS")

cors_origins = [
    "http://letta.localhost",
    "http://localhost:8283",
    "http://localhost:8083",
    "http://localhost:3000",
    "http://localhost:4200",
]

# attach the env_cors_origins to the cors_origins if it exists
if env_cors_origins:
    cors_origins.extend(env_cors_origins.split(","))

def _constants_letta_dir() -> str:
    """single source of truth — constants.LETTA_DIR honors the env
    var AND treats an empty value as unset (falling back to ~/.letta),
    unlike os.environ.get with a default. Without this, LETTA_DIR="" gave
    settings a "" path (cwd-relative logs/pg_uri/conf.yaml)."""
    from letta.constants import LETTA_DIR

    return str(LETTA_DIR)


def _read_secret_file(path: str, treat_unreadable_as_absent: bool = False) -> Optional[str]:
    """Read a 0600 secret file as text with one trailing newline stripped
    (matching `$(cat ...)` shell semantics, which is how startup.sh reads
    the same files). Returns None when the file does not exist — and, for
    the Postgres password files only, when it exists but cannot be read
    (PGDATA is 0700 postgres-owned, so a non-root process can hit
    PermissionError; the caller falls back). The content is never logged
    by this helper. Key files keep the default: any read error raises,
    because a key must never degrade silently to "no key"."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        return None
    except (PermissionError, IsADirectoryError) as e:
        if treat_unreadable_as_absent:
            logger.debug(f"Secret file {path} is not readable ({type(e).__name__}); treating it as absent")
            return None
        raise
    except UnicodeDecodeError as e:
        raise ValueError(f"Secret file {path} is not valid UTF-8 text") from e
    if content.endswith("\n"):
        content = content[:-1]
    return content


def _read_managed_pg_password() -> Optional[str]:
    """The internal-Postgres password file, in the same order startup.sh
    reads them: the PGDATA copy first (it wins when both exist), then the
    LETTA_DIR copy. Returns None when neither exists or neither is
    readable (callers keep their existing fallback)."""
    pgdata_dir = os.environ.get("PGDATA") or "/var/lib/postgresql/data"
    pgdata_copy = _read_secret_file(os.path.join(pgdata_dir, ".letta_pg_password"), treat_unreadable_as_absent=True)
    if pgdata_copy is not None:
        return pgdata_copy
    for candidate in _managed_letta_dirs():
        copy_ = _read_secret_file(os.path.join(candidate, "pg_password"), treat_unreadable_as_absent=True)
        if copy_ is not None:
            return copy_
    return None


# The managed key lives under <letta_dir>/keys/encryption_key so that a
# docker exec'd CLI — which inherits no environment — still resolves the
# same key the server uses.
_MANAGED_KEY_SUBPATH = os.path.join("keys", "encryption_key")
# The image's data directory: startup.sh exports LETTA_DIR=/data/letta into
# its own process, but a `docker exec`'d CLI inherits the container
# environment — where LETTA_DIR may be unset — and would otherwise resolve
# the managed files at ~/.letta and miss them. When LETTA_DIR is unset the
# managed-location lookup checks this directory too (the same choice
# startup.sh makes); an explicitly set LETTA_DIR is never widened.
_IMAGE_DATA_DIR = "/data/letta"
_KEY_CHARSET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")
_KEY_MIN_LENGTH = 32


def _managed_letta_dirs() -> list:
    """The directories the managed-file lookup consults: the resolved
    LETTA_DIR always; the image's /data/letta as well — only when LETTA_DIR
    is unset — so a docker exec'd CLI (no environment) finds the files the
    server wrote there."""
    dirs = [str(_constants_letta_dir())]
    explicit = os.environ.get("LETTA_DIR")
    if not explicit and _IMAGE_DATA_DIR != dirs[0]:
        dirs.append(_IMAGE_DATA_DIR)
    return dirs

# Each distinct source is logged once; the key value and length never are.
_LOGGED_KEY_SOURCES: set = set()


def _validate_key_file(path: str, content: str) -> str:
    """A key file must hold at least 32 characters from [A-Za-z0-9_-] after
    one trailing newline is stripped. Anything else is a hard error naming
    the file — a typo must never degrade silently to 'no key'."""
    if content == "":
        raise ValueError(f"Encryption key file {path} is empty")
    if len(content) < _KEY_MIN_LENGTH:
        raise ValueError(f"Encryption key file {path} is too short (minimum {_KEY_MIN_LENGTH} characters)")
    if any(ch not in _KEY_CHARSET for ch in content):
        raise ValueError(f"Encryption key file {path} contains characters outside [A-Za-z0-9_-]")
    return content


# read pg_uri from ~/.letta/pg_uri or set to none, this is to support Letta Desktop
default_pg_uri = None

## check if --use-file-pg-uri is passed
import sys

if "--use-file-pg-uri" in sys.argv:
    try:
        with open(str(Path(_constants_letta_dir()) / "pg_uri"), "r") as f:
            default_pg_uri = f.read()
            print("Read pg_uri from the pg_uri file (value not printed — may contain credentials)")
    except (FileNotFoundError, PermissionError, OSError):
        pass  # absent OR unreadable (sandbox uid: /root is EACCES) — treat as absent


class DatabaseChoice(str, Enum):
    POSTGRES = "postgres"
    SQLITE = "sqlite"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="letta_", extra="ignore")

    # v0.16.44: the admin credential is not accepted on data-plane routes
    # (app and app_no_user scopes) unless explicitly allowed. "deny" is the
    # default: data routes want an app credential. "allow" keeps the legacy
    # behaviour (user_id header or default user) with a deprecation warning
    # and an audit event.
    admin_data_plane: Literal["allow", "deny"] = "deny"

    #  migration aid (plan v4, flagged to the operator): restore the
    #  trusted `user_id` header for app requests WITHOUT identity
    # config. Default OFF — an app with identity_config never falls back
    # to the header, and the startup warns when this is on.
    # Both names are accepted (the docs and the startup warning say
    # LETTA_ALLOW_APP_USER_HEADER; the field's env name is
    # LETTA_APP_ALLOW_USER_HEADER); the documented name is canonical.
    app_allow_user_header: bool = Field(
        default=False,
        validation_alias=AliasChoices("letta_allow_app_user_header", "letta_app_allow_user_header", "app_allow_user_header"),
    )

    # Run limits: the deployment defaults are ON. An operator can lower
    # them or disable one explicitly with 0 (warned once at startup);
    # unset means these defaults. Negative values are refused at startup.
    default_token_budget_run: int = 500_000
    run_wall_clock_seconds: int = 900
    # reading one uploaded file (PDF, Word, slides): its process may use this much, then the file is refused
    file_parser_memory_mb: int = 2048
    file_parser_seconds: int = 300
    # tool loop detection: a concrete on-config by default; the policy
    # loader merges it under any stored policy
    default_loop_detection: dict = Field(
        default_factory=lambda: {"enabled": True, "window": 8, "threshold": 4}
    )
    # the operator switch for per-agent budget increases: without it,
    # per-agent values can only lower budgets; with it, an increase comes
    # only from an admin-written agent_security_overrides row of kind
    # 'budget_increase' (audited), never from agent metadata
    allow_agent_budget_increase: bool = False
    # operator switch: allow run_code_with_tools on agents whose loop
    # detection came from the deployment default rather than an
    # admin-stored policy
    allow_run_code_with_tools: bool = False
    # v0.16.44: content/tool validation is ON by default (in audit mode);
    # this is the operator's off switch, warned once at startup
    content_validation_default: bool = True
    # v0.16.44: what happens when tool-argument validation flags a call —
    # "audit" records ARG_VALIDATION_FLAGGED and proceeds (the default),
    # "deny" refuses the call; a validator crash refuses under deny and
    # proceeds-with-event under audit
    arg_validation_mode: str = "audit"

    @field_validator("default_token_budget_run", "run_wall_clock_seconds")
    @classmethod
    def _run_limit_settings_are_not_negative(cls, v):
        if v is None or v < 0:
            raise ValueError("run-limit settings refuse negative values (0 disables, explicitly)")
        return v

    @field_validator("arg_validation_mode")
    @classmethod
    def _arg_validation_mode_is_known(cls, v):
        if v not in ("audit", "deny"):
            raise ValueError("arg_validation_mode must be 'audit' or 'deny'")
        return v

    # the tool-result / file-content data labels at request render
    # (defaults on; off restores the pre-label bodies exactly)
    label_tool_results: bool = True

    letta_dir: Optional[Path] = Field(
        Path(_constants_letta_dir()),
        alias="LETTA_DIR",
    )

    @field_validator("letta_dir", mode="before")
    @classmethod
    def _empty_letta_dir_is_unset(cls, v):
        # LETTA_DIR="" via the env alias yields Path("") == "." —
        # treat empty as unset and fall back to the constants default.
        if v is None or (isinstance(v, (str, Path)) and not str(v).strip()):
            return Path(_constants_letta_dir())
        return v
    debug: Optional[bool] = False
    cors_origins: Optional[list] = cors_origins
    environment: Optional[str] = Field(
        default=None,
        description="Application environment (prod, dev, canary, etc. - lowercase values used for OTEL tags)",
    )

    # SSE Streaming keepalive settings
    enable_keepalive: bool = Field(True, description="Enable keepalive messages in SSE streams to prevent timeouts")
    keepalive_interval: float = Field(20.0, description="Seconds between keepalive messages (default: 20)")

    # Server-side step ceiling: requested step counts above this are clamped
    # down to it at every agent step-loop entry (clamp_max_steps), and a
    # request without a step count uses the default (50) or this ceiling if
    # it is lower. Must be at least 1. This bounds a single agent step loop;
    # group max_turns is a separate setting and is not clamped by this.
    max_steps_ceiling: int = Field(
        default=50,
        ge=1,
        description="Upper bound on requested agent step counts. Requests above it run at the ceiling; a request without a step count uses the default (50), or this ceiling if it is lower.",
    )

    # SSE Streaming cancellation settings
    enable_cancellation_aware_streaming: bool = Field(True, description="Enable cancellation aware streaming")

    # Exfiltration canary opt-out (security-adjacent server setting).
    # Default True: the canary stays armed for all consumers. Single-user,
    # zero-injection-surface deployments may opt out — semantics documented
    # in the field description (pre-existing __canary__ blocks stay as
    # inert prompt text; all other security subsystems unconditional).
    # v0.16.43: time budget (seconds) for the startup stored-secret scan.
    # The scan pages sandbox-config and agent env vars in the background and
    # warns when a stored value carries a server secret. A value <= 0 disables
    # the scan entirely (one info line at startup). The budget bounds real
    # time (page fetches are awaited with the remaining budget), so the scan
    # never delays startup or burdens the event loop meaningfully.
    secret_scan_budget_seconds: float = Field(
        default=5.0,
        description=(
            "Time budget in seconds for the startup stored-secret scan. "
            "The scan is a background task; when the budget expires it logs "
            "'scan incomplete' and stops. Values <= 0 disable the scan."
        ),
    )

    canary_enabled: bool = Field(
        default=True,
        description=(
            "Enable the exfiltration canary subsystem (canary token block, "
            "output filtering, tool-arg checks). Default True. Set False for "
            "deployments with no injection surface (e.g. zero-tool single-user "
            "supervisors) to avoid the streaming holdback latency. When False: "
            "no canary blocks are created or loaded and no filtering runs; "
            "PRE-EXISTING __canary__ blocks remain as inert system-prompt text. "
            "A canary-off deployment knowingly forgoes this one defense — all "
            "other security subsystems (policy engine, audit log, secret "
            "scanner, tool validators) remain unconditional."
        ),
    )

    # default handles
    default_llm_handle: Optional[str] = None
    default_embedding_handle: Optional[str] = None

    # database configuration
    pg_db: Optional[str] = None
    pg_user: Optional[str] = None
    pg_password: Optional[str] = None
    pg_host: Optional[str] = None
    pg_port: Optional[int] = None
    pg_uri: Optional[str] = default_pg_uri  # option to specify full uri
    pg_pool_size: int = 25  # Concurrent connections
    pg_max_overflow: int = 10  # Overflow limit
    pg_pool_timeout: int = 30  # Seconds to wait for a connection
    pg_pool_recycle: int = 1800  # When to recycle connections
    pg_echo: bool = False  # Logging
    pool_pre_ping: bool = True  # Pre ping to check for dead connections
    pool_use_lifo: bool = True
    disable_sqlalchemy_pooling: bool = True
    db_max_concurrent_sessions: Optional[int] = None

    redis_host: Optional[str] = Field(default=None, description="Host for Redis instance")
    redis_port: Optional[int] = Field(default=6379, description="Port for Redis instance")
    # v0.16.41: internal Redis runs with a generated password
    # (loopback bind). The env var is LETTA_REDIS_PASSWORD.
    redis_password: Optional[str] = Field(default=None, description="Password for Redis instance")

    plugin_register: Optional[str] = None

    # Object storage (used for git-backed memory repos)
    #
    # Prefer configuring a single URI rather than multiple provider-specific env vars.
    # Example:
    #   LETTA_OBJECT_STORE_URI="gs://my-bucket/repository?project=my-gcp-project"
    object_store_uri: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LETTA_OBJECT_STORE_URI"),
        description="Object store URI for memory repositories (e.g., gs://bucket/prefix?project=...).",
    )

    # Optional overrides for URI query params. These are primarily useful for deployments
    # where you want to keep the URI stable but inject environment-specific settings.
    object_store_project: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LETTA_OBJECT_STORE_PROJECT"),
        description="Optional project override for object store clients (e.g., GCS project).",
    )

    # memfs service URL - when set, git memory operations are proxied to the memfs service
    # instead of running locally. This enables separating git/GCS operations into a dedicated service.
    memfs_service_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LETTA_MEMFS_SERVICE_URL"),
        description="URL of the memfs service (e.g., http://memfs-py:8285). When set, git memory operations use this service.",
    )

    # multi agent settings
    multi_agent_send_message_max_retries: int = 3
    multi_agent_send_message_timeout: int = 20 * 60
    multi_agent_concurrent_sends: int = 50

    # telemetry logging
    otel_exporter_otlp_endpoint: str | None = None  # otel default: "http://localhost:4317"

    # clickhouse (for OTEL traces reader)
    clickhouse_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("CLICKHOUSE_ENDPOINT", "letta_clickhouse_endpoint"),
        description="ClickHouse endpoint URL",
    )
    clickhouse_database: str | None = Field(
        default="otel",
        validation_alias=AliasChoices("CLICKHOUSE_DATABASE", "letta_clickhouse_database"),
        description="ClickHouse database name",
    )
    clickhouse_username: str | None = Field(
        default="default",
        validation_alias=AliasChoices("CLICKHOUSE_USERNAME", "letta_clickhouse_username"),
        description="ClickHouse username",
    )
    clickhouse_password: str | None = Field(
        default=None,
        validation_alias=AliasChoices("CLICKHOUSE_PASSWORD", "letta_clickhouse_password"),
        description="ClickHouse password",
    )
    otel_preferred_temporality: int | None = Field(
        default=1, ge=0, le=2, description="Exported metric temporality. {0: UNSPECIFIED, 1: DELTA, 2: CUMULATIVE}"
    )
    disable_tracing: bool = Field(default=False, description="Disable OTEL Tracing")
    track_last_agent_run: bool = Field(default=False, description="Update last agent run metrics")
    track_errored_messages: bool = Field(default=True, description="Enable tracking for errored messages")
    track_stop_reason: bool = Field(default=True, description="Enable tracking stop reason on steps.")
    track_agent_run: bool = Field(default=True, description="Enable tracking agent run with cancellation support")
    track_provider_trace: bool = Field(
        default=False,
        description="Enable tracking raw llm request and response at each step. OFF by default: the trace carries the raw provider request and response.",
    )

    # LLM trace storage for analytics (direct ClickHouse, bypasses OTEL for large payloads)
    # TTL is configured in the ClickHouse DDL (default 90 days)
    store_llm_traces: bool = Field(
        default=False,
        description="Enable storing LLM traces in ClickHouse for cost analytics",
    )

    # FastAPI Application Settings
    uvicorn_workers: int = 1
    uvicorn_reload: bool = False
    uvicorn_timeout_keep_alive: int = 5

    use_uvloop: bool = Field(default=False, description="Enable uvloop as asyncio event loop.")
    use_granian: bool = Field(default=False, description="Use Granian for workers")
    sqlalchemy_tracing: bool = False

    # event loop parallelism
    event_loop_threadpool_max_workers: int = 43

    # experimental toggle
    use_vertex_structured_outputs_experimental: bool = False
    use_asyncio_shield: bool = True
    # Gate using Temporal (Lettuce) for file uploads via folders endpoint
    use_lettuce_for_file_uploads: bool = False

    # Database pool monitoring
    enable_db_pool_monitoring: bool = True  # Enable connection pool monitoring
    db_pool_monitoring_interval: int = 30  # Seconds between pool stats collection

    # cron job parameters
    enable_batch_job_polling: bool = False
    poll_running_llm_batches_interval_seconds: int = 5 * 60
    poll_lock_retry_interval_seconds: int = 8 * 60
    batch_job_polling_lookback_weeks: int = 2
    batch_job_polling_batch_size: Optional[int] = None

    # for OCR
    mistral_api_key: Optional[str] = None

    # a whole request to a local model server, from sending it to its last piece (letta/llm_api/time_limit.py)
    local_llm_request_timeout_seconds: float = Field(
        default=600.0,
        ge=1.0,
        le=1800.0,
        description="The time limit for a whole request to a local model server, in seconds.",
    )

    # LLM request timeout settings (model + embedding model)
    llm_request_timeout_seconds: float = Field(default=60.0, ge=10.0, le=1800.0, description="Timeout for LLM requests in seconds")
    llm_stream_timeout_seconds: float = Field(
        default=600.0, ge=10.0, le=1800.0, description="Timeout for LLM streaming requests in seconds"
    )

    # For embeddings
    enable_pinecone: bool = False
    pinecone_api_key: Optional[str] = None
    pinecone_source_index: Optional[str] = "sources"
    pinecone_agent_index: Optional[str] = "recall"
    upsert_pinecone_indices: bool = False

    # For tpuf - currently only for archival memories
    use_tpuf: bool = False
    tpuf_api_key: Optional[str] = None
    tpuf_region: str = "gcp-us-central1"
    embed_all_messages: bool = False
    embed_tools: bool = False

    # For encryption
    encryption_key: Optional[str] = None
    # v0.16.44: the key may instead come from a file (LETTA_ENCRYPTION_KEY_FILE),
    # or from the default managed location <letta_dir>/keys/encryption_key that
    # startup.sh writes; see resolved_encryption_key() for the order and the
    # validation rules.
    encryption_key_file: Optional[str] = None
    # v0.16.39: refuse to start when secrets would be stored in plaintext.
    # v0.16.44: the requirement is ON by default — encryption is no longer
    # optional. Setting this to false does NOT disable it (one WARNING says
    # so at startup); the only opt-out is allow_plaintext_secrets below.
    require_encryption: bool = True

    # v0.16.44: the ONLY opt-out from required encryption. With no key and
    # this set, secrets are stored in plaintext (per-write WARNING — the old
    # fallback); with a key, secrets are encrypted as usual. It is refused on
    # a database that already carries an encryption_key_check row (startup
    # and preflight): an encrypted database cannot silently become plaintext.
    allow_plaintext_secrets: bool = False

    # File processing timeout settings
    file_processing_timeout_minutes: int = 30
    file_processing_timeout_error_message: str = "File processing timed out after {} minutes. Please try again."

    # Letta client settings for tool execution
    default_base_url: str = Field(default="http://localhost:8283", description="Default base URL for Letta client in tool execution")
    default_token: Optional[str] = Field(default=None, description="Default token for Letta client in tool execution")

    # enabling letta_agent_v1 architecture
    use_letta_v1_agent: bool = False

    # Archival memory token limit
    archival_memory_token_limit: int = 8192

    # Security: Disable default actor fallback
    no_default_actor: bool = Field(
        default=False,
        description="When true, prevents fallback to default actor in get_actor_or_default_async. Raises NoResultFound if actor_id is None.",
    )

    def resolved_encryption_key(self) -> tuple:
        """Resolve the encryption key from, in order:

        1. the LETTA_ENCRYPTION_KEY environment variable (this field);
        2. the file named by LETTA_ENCRYPTION_KEY_FILE (this field);
        3. <letta_dir>/keys/encryption_key, the managed location
           startup.sh writes, when that file exists — this lets a docker
           exec'd CLI find the key without environment variables.

        File contents are read as text with one trailing newline stripped
        and must be at least 32 characters from [A-Za-z0-9_-]. An empty,
        short or invalid file raises, naming the file — never a silent
        fall-through to "no key". When both the environment and a key file
        are present and differ, this raises naming both sources; identical
        values are accepted.

        Returns (key_or_None, source) where source is "env", "file:<path>"
        or "none". The source is logged once per distinct value; the key,
        its length and any part of it are never logged.
        """
        env_key = self.encryption_key
        file_path = self.encryption_file_path()
        file_key = _validate_key_file(file_path, _read_secret_file(file_path)) if file_path is not None else None

        if env_key and file_key is not None and env_key != file_key:
            raise ValueError(
                f"Two different encryption keys are configured: the LETTA_ENCRYPTION_KEY environment variable and the key file {file_path}. "
                "Set only one, or make them identical."
            )

        if env_key:
            source = "env"
        elif file_key is not None:
            source = f"file:{file_path}"
        else:
            source = "none"

        if source not in _LOGGED_KEY_SOURCES:
            _LOGGED_KEY_SOURCES.add(source)
            if source != "none":
                logger.info(f"Encryption key source: {source}")

        key = env_key or file_key
        return key, source

    def encryption_file_path(self) -> Optional[str]:
        """The key file to consult: the explicit setting when set, otherwise
        the managed location when that file exists — under the resolved
        LETTA_DIR, and (with LETTA_DIR unset) under the image's data
        directory as well. None when neither exists."""
        if self.encryption_key_file:
            return self.encryption_key_file
        for candidate in _managed_letta_dirs():
            managed = os.path.join(candidate, _MANAGED_KEY_SUBPATH)
            if os.path.exists(managed):
                return managed
        return None

    @property
    def letta_pg_uri(self) -> str:
        if self.pg_uri:
            return self.pg_uri
        elif self.pg_db and self.pg_user and self.pg_password and self.pg_host and self.pg_port:
            return f"postgresql+pg8000://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/{self.pg_db}"
        else:
            # v0.16.44: in the single-container internal-Postgres layout the
            # password lives in a 0600 file (startup.sh writes it); a
            # docker exec'd CLI has no env vars, so read the same files in
            # the same order startup.sh does. The password is URL-escaped
            # and is never logged or included in exception text.
            managed_password = _read_managed_pg_password()
            if managed_password is not None:
                return f"postgresql+pg8000://letta:{quote(managed_password, safe='')}@localhost:5432/letta"
            return "postgresql+pg8000://letta:letta@localhost:5432/letta"

    # add this property to avoid being returned the default
    # reference: https://github.com/letta-ai/letta/issues/1362
    @property
    def letta_pg_uri_no_default(self) -> str:
        if self.pg_uri:
            return self.pg_uri
        elif self.pg_db and self.pg_user and self.pg_password and self.pg_host and self.pg_port:
            return f"postgresql+pg8000://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/{self.pg_db}"
        else:
            return None

    @property
    def database_engine(self) -> DatabaseChoice:
        return DatabaseChoice.POSTGRES if self.letta_pg_uri_no_default else DatabaseChoice.SQLITE

    @property
    def plugin_register_dict(self) -> dict:
        plugins = {}
        if self.plugin_register:
            for plugin in self.plugin_register.split(";"):
                name, target = plugin.split("=")
                plugins[name] = {"target": target}
        return plugins

    @property
    def use_clickhouse_for_provider_traces(self) -> bool:
        """Check if ClickHouse backend is configured for provider traces."""
        # Access global telemetry_settings (defined at module level after this class)
        import sys

        module = sys.modules[__name__]
        return "clickhouse" in getattr(module, "telemetry_settings").provider_trace_backends


class TestSettings(Settings):
    model_config = SettingsConfigDict(env_prefix="letta_test_", extra="ignore")

    letta_dir: Path | None = Field(Path.home() / ".letta/test", alias="LETTA_TEST_DIR")


class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="letta_logging_", extra="ignore")
    debug: bool = Field(default=False, description="Enable debugging for logging")
    json_logging: bool = Field(
        default=False,
        description="Enable structured JSON logging (recommended).",
    )
    log_level: str | None = Field("WARNING", description="Logging level")
    letta_log_path: Path | None = Field(
        Path(_constants_letta_dir()) / "logs" / "Letta.log"
    )
    verbose_telemetry_logging: bool = Field(default=False)


class TelemetrySettings(BaseSettings):
    """Configuration for telemetry and observability integrations."""

    model_config = SettingsConfigDict(env_prefix="letta_telemetry_", extra="ignore")

    # Datadog APM and Profiling
    enable_datadog: bool = Field(default=False, description="Enable Datadog profiling. Environment is pulled from settings.environment.")
    datadog_agent_host: str = Field(
        default="localhost",
        description="Datadog agent hostname or IP address. Use service name for Kubernetes (e.g., 'datadog-cluster-agent').",
    )
    datadog_agent_port: int = Field(default=8126, ge=1, le=65535, description="Datadog trace agent port (typically 8126 for traces).")
    datadog_service_name: str = Field(default="letta-server", description="Service name for Datadog profiling.")

    datadog_profiling_enabled: bool = Field(default=False, description="Enable Datadog profiling.")

    datadog_profiling_memory_enabled: bool = Field(default=False, description="Enable memory profiling in Datadog.")
    datadog_profiling_heap_enabled: bool = Field(default=False, description="Enable heap profiling in Datadog.")

    # Datadog Source Code Integration (optional, tightly coupled with profiling)
    # These settings link profiling data and traces to specific Git commits,
    # enabling code navigation directly from Datadog UI to GitHub/GitLab.
    datadog_git_repository_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DD_GIT_REPOSITORY_URL", "datadog_git_repository_url"),
        description="Git repository URL (e.g., 'https://github.com/org/repo'). Set at build time.",
    )
    datadog_git_commit_sha: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DD_GIT_COMMIT_SHA", "datadog_git_commit_sha"),
        description="Git commit SHA for the deployed code. Set at build time with 'git rev-parse HEAD'.",
    )
    datadog_main_package: str = Field(
        default="letta",
        validation_alias=AliasChoices("DD_MAIN_PACKAGE", "datadog_main_package"),
        description="Primary Python package name for source code linking. Datadog uses this setting to determine which code is 'yours' vs. third-party dependencies.",
    )

    # Provider trace backend selection (comma-separated for multi-backend support)
    provider_trace_retention_days: int = Field(
        default=7,
        ge=1,
        description="How long provider traces are kept before the retention job deletes them (days).",
    )
    security_event_retention_days: int = Field(
        default=365,
        ge=90,
        le=3650,
        description="How long security events are kept (days). The date up to which they are deleted moves on by at most ten days "
        "for each day that the server runs, so that a wrong clock deletes little. After a change from 365 to 90 it takes about a "
        "month until the older ones are gone.",
    )
    provider_trace_retention_interval_minutes: int = Field(
        default=60,
        ge=1,
        description="How often the provider trace retention job runs (minutes).",
    )
    provider_trace_backend: str = Field(
        default="postgres",
        description="Provider trace storage backends (comma-separated): 'postgres', 'clickhouse', 'socket'. Example: 'postgres,socket' for dual-write.",
    )
    socket_path: str = Field(
        default="/var/run/telemetry/telemetry.sock",
        validation_alias=AliasChoices("TELEMETRY_SOCKET", "socket_path"),
        description="Unix socket path for socket backend.",
    )
    source: str | None = Field(
        default=None,
        description="Source identifier for telemetry (memgpt-server, lettuce-py, etc.).",
    )
    provider_trace_pg_metadata_only: bool = Field(
        default=False,
        description="Write only metadata to Postgres (no request/response JSON). Requires provider_trace_metadata table to exist.",
    )

    @property
    def provider_trace_backends(self) -> list[str]:
        """Parse comma-separated backend list."""
        return [b.strip() for b in self.provider_trace_backend.split(",") if b.strip()]

    @property
    def socket_backend_enabled(self) -> bool:
        """Check if socket backend is enabled."""
        return "socket" in self.provider_trace_backends


class ReadinessSettings(BaseSettings):
    """Readiness enforcement configuration. All gates default to OFF (non-breaking)."""

    model_config = SettingsConfigDict(env_prefix="letta_readiness_", extra="ignore")

    # Master kill switch — enables health probe integration with readiness_state module.
    # When False (default), /v1/health/ always returns 200 regardless of internal state.
    enforcement_enabled: bool = Field(default=False, description="Gate /v1/health/ on internal readiness state.")

    # When True, /v1/health/ returns 503 during draining state (graceful shutdown signal to k8s).
    drain_returns_503: bool = Field(default=True, description="Return HTTP 503 when readiness state is 'draining'.")

    # When True, event loop lag above threshold triggers degraded state.
    event_loop_lag_gating_enabled: bool = Field(default=False, description="Gate readiness on event loop lag threshold.")
    event_loop_lag_threshold_ms: float = Field(
        default=5000.0, ge=100.0, description="Event loop lag threshold (ms) for degraded transition."
    )

    # When True, fg in-flight count above threshold triggers degraded state.
    fg_in_flight_gating_enabled: bool = Field(default=False, description="Gate readiness on foreground in-flight count.")
    fg_in_flight_threshold: int = Field(default=10, ge=1, description="Foreground in-flight count threshold per pod.")

    # When True, bg in-flight count above threshold triggers degraded state.
    bg_in_flight_gating_enabled: bool = Field(default=False, description="Gate readiness on background in-flight count.")
    bg_in_flight_threshold: int = Field(default=15, ge=1, description="Background in-flight count threshold per pod.")

    # When True, request admission wait above threshold triggers degraded state.
    admission_wait_gating_enabled: bool = Field(default=False, description="Gate readiness on request admission wait.")
    admission_wait_threshold_ms: float = Field(default=300.0, ge=10.0, description="Admission wait threshold (ms) for degraded transition.")

    # Stabilization window prevents flapping: state must be consistently bad for this many seconds before degrading.
    degraded_stabilization_seconds: float = Field(
        default=30.0, ge=0.0, description="Seconds of sustained overload before transitioning to degraded."
    )
    # Recovery: state must be healthy for this long before returning to ready.
    recovery_stabilization_seconds: float = Field(
        default=15.0, ge=0.0, description="Seconds of sustained health before recovering from degraded."
    )


# singleton
settings = Settings(_env_parse_none_str="None")
test_settings = TestSettings()
model_settings = ModelSettings()
tool_settings = ToolSettings()
summarizer_settings = SummarizerSettings()
log_settings = LogSettings()
telemetry_settings = TelemetrySettings()
readiness_settings = ReadinessSettings()


class EmissionsSettings(BaseSettings):
    """Infrastructure-level emissions tracking configuration.

    These are deployment properties, not model properties. A model doesn't have
    a grid zone — the server it runs on does. Read via env vars with
    LETTA_EMISSIONS_ prefix.
    """

    model_config = SettingsConfigDict(env_prefix="letta_emissions_", extra="ignore")

    track_emissions: bool = Field(
        default=True,
        description="Enable per-request emissions estimation for all LLM calls.",
    )
    electricity_mix_zone: Optional[str] = Field(
        default=None,
        description="Grid carbon intensity zone (ISO 3166-1 alpha-2 or sub-region). "
        "e.g. 'SE', 'US-OR', 'US-OR-BPA'. None = world average.",
    )
    grid_intensity_gco2e_per_kwh: Optional[float] = Field(
        default=None,
        description="Override grid carbon intensity in gCO2e/kWh. Takes priority over zone lookup.",
    )
    gpu_power_watts: Optional[float] = Field(
        default=None,
        description="GPU TDP in watts for local inference energy estimation.",
    )
    model_tokens_per_second: Optional[float] = Field(
        default=None,
        description="Measured tokens/second for local inference.",
    )
    gpu_metrics_url: Optional[str] = Field(
        default=None,
        description="URL of GPU metrics sidecar (nvidia-gpu-metrics-api, DCGM-Exporter, or nvidia-smi-web).",
    )
    enable_hardware_monitor: bool = Field(
        default=False,
        description="Enable CodeCarbon hardware measurement. Requires --gpus all and /sys/class/powercap.",
    )
    ecologits_default_zone: str = Field(
        default="WOR",
        description="EcoLogits zone for server startup (ISO 3166-1 alpha-3).",
    )
    electricity_maps_api_key: Optional[str] = Field(
        default=None,
        description="Electricity Maps API key for real-time grid carbon intensity.",
    )
    watttime_api_key: Optional[str] = Field(
        default=None,
        description="WattTime API key for real-time grid carbon intensity.",
    )


emissions_settings = EmissionsSettings()


class FilePersistenceSettings(BaseSettings):
    """Per-agent file workspace configuration.

    Controls the agent's scratch directory for deliverable outputs
    (reports, CSVs, JSON, source code). Read via env vars with
    LETTA_FILE_PERSISTENCE_ prefix.
    """

    model_config = SettingsConfigDict(env_prefix="letta_file_persistence_", extra="ignore")

    max_file_size_bytes: int = Field(
        default=10_000_000,
        description="Per-file size limit in bytes. Default: 10MB.",
    )
    max_total_size_bytes: int = Field(
        default=50_000_000,
        description="Per-agent total storage limit in bytes. Default: 50MB.",
    )
    agent_files_dir: Optional[str] = Field(
        default=None,
        description="Root directory for agent file workspaces. Default: {letta_dir}/agent_files/.",
    )


file_persistence_settings = FilePersistenceSettings()
