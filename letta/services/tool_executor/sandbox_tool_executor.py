import traceback
from typing import Any, Dict, Optional

from letta.log import get_logger
from letta.otel.tracing import trace_method
from letta.schemas.agent import AgentState
from letta.schemas.enums import SandboxType
from letta.schemas.sandbox_config import SandboxConfig
from letta.schemas.tool import Tool
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.schemas.user import User
from letta.services.agent_manager import AgentManager
from letta.services.helpers.tool_execution_helper import SandboxRefusalError, ToolVenvDisabledError
from letta.services.sandbox_credentials_service import SandboxCredentialsService
from letta.services.tool_executor.tool_executor_base import ToolExecutor
from letta.services.tool_sandbox.local_sandbox import AsyncToolSandboxLocal
from letta.settings import tool_settings
from letta.types import JsonDict
from letta.utils import get_friendly_error_msg

logger = get_logger(__name__)


class SandboxToolExecutor(ToolExecutor):
    """Executor for sandboxed tools."""

    def __init__(
        self,
        message_manager=None,
        agent_manager=None,
        block_manager=None,
        run_manager=None,
        passage_manager=None,
        actor=None,
        attribution=None,
    ):
        super().__init__(
            message_manager=message_manager,
            agent_manager=agent_manager,
            block_manager=block_manager,
            run_manager=run_manager,
            passage_manager=passage_manager,
            actor=actor,
        )
        self.attribution = attribution

    @trace_method
    async def execute(
        self,
        function_name: str,
        function_args: JsonDict,
        tool: Tool,
        actor: User,
        agent_state: Optional[AgentState] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        sandbox_env_vars: Optional[Dict[str, Any]] = None,
    ) -> ToolExecutionResult:
        # Store original memory state
        if agent_state:
            orig_memory_str = agent_state.memory.compile(llm_config=agent_state.llm_config)
        else:
            orig_memory_str = None

        # Fetch credentials from webhook
        credentials_service = SandboxCredentialsService()

        fetched_credentials = await credentials_service.fetch_credentials(
            actor=actor,
            tool_name=tool.name,
            agent_id=agent_state.id if agent_state else None,
        )

        # Merge fetched credentials with provided sandbox_env_vars
        if sandbox_env_vars is None:
            sandbox_env_vars = {}

        # inject some extra env such as PROJECT_ID from agent_state
        if agent_state and agent_state.project_id:
            fetched_credentials["PROJECT_ID"] = agent_state.project_id

        sandbox_env_vars = {**fetched_credentials, **sandbox_env_vars}

        try:
            # Prepare function arguments
            function_args = self._prepare_function_args(function_args, tool, function_name)

            agent_state_copy = self._create_agent_state_copy(agent_state) if agent_state else None

            # Execute in sandbox with Modal first (if configured and requested), then fallback to E2B/LOCAL
            # Try Modal if: (1) Modal credentials configured AND (2) tool requests Modal via metadata
            tool_requests_modal = tool.metadata_ and tool.metadata_.get("sandbox") == "modal"
            modal_configured = tool_settings.modal_sandbox_enabled

            tool_execution_result = None

            # Try Modal first if both conditions met
            if tool_requests_modal and modal_configured:
                try:
                    from letta.services.tool_sandbox.modal_sandbox import AsyncToolSandboxModal

                    logger.info(f"Attempting Modal execution for tool {tool.name}")
                    sandbox = AsyncToolSandboxModal(
                        function_name,
                        function_args,
                        actor,
                        tool_id=tool.id,
                        agent_id=agent_state.id if agent_state else None,
                        project_id=agent_state.project_id if agent_state else None,
                        tool_object=tool,
                        sandbox_config=sandbox_config,
                        sandbox_env_vars=sandbox_env_vars,
                        organization_id=actor.organization_id,
                    )
                    # TODO: pass through letta api key
                    tool_execution_result = await sandbox.run(agent_state=agent_state_copy, additional_env_vars=sandbox_env_vars)
                except Exception as e:
                    # Modal execution failed, log and fall back to E2B/LOCAL
                    logger.warning(f"Modal execution failed for tool {tool.name}: {e}. Falling back to {tool_settings.sandbox_type.value}")
                    tool_execution_result = None

            # Fallback to E2B, DOCKER, or LOCAL if Modal wasn't tried or failed
            if tool_execution_result is None:
                # The sandbox gates refuse (SandboxRefusalError: the
                # identity/uid gates, the local-sandbox fail-closed opt-in)
                # or fail closed (ToolVenvDisabledError) — the named
                # refusal becomes an error result and one tool_denied
                # audit event, through this single wiring point.
                SANDBOX_GATE_DENIED_MESSAGE = "This tool call was refused by the sandbox security gate."
                NETWORK_GRANT_MISSING_MESSAGE = (
                    "This tool declares network access but has no valid network grant; networking is blocked for this run."
                )

                if tool_settings.sandbox_type == SandboxType.E2B:
                    from letta.services.tool_sandbox.e2b_sandbox import AsyncToolSandboxE2B

                    sandbox = AsyncToolSandboxE2B(
                        function_name,
                        function_args,
                        actor,
                        tool_id=tool.id,
                        agent_id=agent_state.id if agent_state else None,
                        project_id=agent_state.project_id if agent_state else None,
                        tool_object=tool,
                        sandbox_config=sandbox_config,
                        sandbox_env_vars=sandbox_env_vars,
                    )
                elif tool_settings.sandbox_type == SandboxType.LANDLOCK:
                    from letta.services.tool_sandbox.landlock_sandbox import AsyncToolSandboxLandlock

                    # v0.16.37 (rig catch): auto-promote BEFORE construction.
                    # The old code rebound the LOCAL sandbox_config after the
                    # sandbox object had already snapshotted it — the promote
                    # was dead code, so requires_network tools silently had
                    # connect() blocked by seccomp.
                    # v0.16.44: the promote also requires a network grant for
                    # this tool whose hash still matches the tool's source,
                    # requirements and type — the runtime hash check is what
                    # binds, so a source change through ANY path voids the
                    # grant in effect. Fail closed: an unreadable grants
                    # store counts as no grant.
                    sandbox_config, _granted = await self._resolve_sandbox_network(tool, sandbox_config, actor)
                    if tool.metadata_ and tool.metadata_.get("requires_network") and not _granted:
                        # a downgrade: the call runs, but networking is
                        # blocked because no valid grant is in effect —
                        # recorded the same way a refusal is
                        from letta.services.tool_executor.builtin_tool_executor import _audit_sandbox_tool_denied

                        await _audit_sandbox_tool_denied(
                            agent_state, actor, tool.name, NETWORK_GRANT_MISSING_MESSAGE, attribution=self.attribution
                        )
                    sandbox = AsyncToolSandboxLandlock(
                        function_name,
                        function_args,
                        actor,
                        tool_id=tool.id,
                        agent_id=agent_state.id if agent_state else None,
                        project_id=agent_state.project_id if agent_state else None,
                        tool_object=tool,
                        sandbox_config=sandbox_config,
                        sandbox_env_vars=sandbox_env_vars,
                    )
                else:
                    sandbox = AsyncToolSandboxLocal(
                        function_name,
                        function_args,
                        actor,
                        tool_id=tool.id,
                        agent_id=agent_state.id if agent_state else None,
                        project_id=agent_state.project_id if agent_state else None,
                        tool_object=tool,
                        sandbox_config=sandbox_config,
                        sandbox_env_vars=sandbox_env_vars,
                    )

                try:
                    tool_execution_result = await sandbox.run(agent_state=agent_state_copy)
                except (ToolVenvDisabledError, SandboxRefusalError) as refusal:
                    # the audit reason is the fixed string; the caller keeps
                    # the named refusal (it carries the remedy), exactly as
                    # before this wiring existed
                    from letta.services.tool_executor.builtin_tool_executor import _audit_sandbox_tool_denied

                    await _audit_sandbox_tool_denied(
                        agent_state, actor, tool.name, SANDBOX_GATE_DENIED_MESSAGE, attribution=self.attribution
                    )
                    logger.warning(f"Tool refused by a sandbox gate: {type(refusal).__name__}")
                    result = self._handle_execution_error(refusal, function_name, str(refusal))
                    # the structured marker carries the caller-facing named
                    # refusal (with its remedy, without the traceback); the
                    # direct route maps it to 403
                    result._refusal_reason = str(refusal)
                    return result

            # Promote staging files (sandbox tools that wrote to .staging/)
            # Isolated from tool execution — a promotion failure should not
            # discard a successful tool result.
            try:
                await sandbox.promote_staging_files(agent_state=agent_state_copy)
            except Exception as e:
                logger.warning(f"Staging file promotion failed (tool result still valid): {e}")

            log_lines = (tool_execution_result.stdout or []) + (tool_execution_result.stderr or [])
            logger.debug("Tool execution log: %s", "\n".join(log_lines))

            # Verify memory integrity
            if agent_state:
                new_memory_str = agent_state.memory.compile(llm_config=agent_state.llm_config)
                assert orig_memory_str == new_memory_str, "Memory should not be modified in a sandbox tool"

            # Update agent memory if needed. The returned memory supplies
            # VALUES only; the target block ids come from the trusted
            # pre-execution memory (the same in-memory state — including
            # any conversation-isolated overrides — that was sent into the
            # sandbox), never from sandbox output.
            if tool_execution_result.agent_state is not None:
                from letta.security.block_writer import AgentToolWriter

                await AgentManager().update_memory_if_changed_async(
                    agent_state.id,
                    tool_execution_result.agent_state.memory,
                    actor,
                    trusted_memory=agent_state.memory,
                    writer=AgentToolWriter(agent_id=agent_state.id),
                )

            return tool_execution_result

        except Exception as e:
            return self._handle_execution_error(e, function_name, traceback.format_exc())

    async def _resolve_sandbox_network(self, tool, sandbox_config, actor):
        """The grant is the ONLY source of network: for every Landlock
        run the wrapper's allow_tcp_connect is exactly "this tool has a
        valid grant whose hash still matches the tool's source,
        requirements and type". A stored config's allow_tcp_connect or
        the LETTA_LANDLOCK_ALLOW_TCP_CONNECT env var no longer gives a
        non-granted tool network; ports and other config narrowing
        still apply to granted tools. Fail closed via has_valid_grant.
        When no config was passed, the run happens on the ORGANIZATION'S
        STORED landlock config — its env vars, ports, sandbox_dir and
        timeouts survive the grant rule; only allow_tcp_connect is
        overridden, on a copy that keeps the stored id (a fresh id would
        make the env-var lookup miss every stored variable).
        Returns (sandbox_config, granted)."""
        from letta.orm.app_security_managers import ToolNetworkGrantManager

        granted = await ToolNetworkGrantManager().has_valid_grant(tool)
        if sandbox_config is None:
            from letta.services.sandbox_config_manager import SandboxConfigManager

            stored = await SandboxConfigManager().get_or_create_default_sandbox_config_async(
                sandbox_type=SandboxType.LANDLOCK, actor=actor
            )
            sandbox_config = SandboxConfig(
                id=stored.id,
                type=stored.type,
                organization_id=stored.organization_id,
                config=stored.config,
            )
        sandbox_config = sandbox_config.model_copy(update={
            "config": {**sandbox_config.config, "allow_tcp_connect": granted}
        })
        return sandbox_config, granted

    @staticmethod
    def _prepare_function_args(function_args: JsonDict, tool: Tool, function_name: str) -> dict:
        """Pass-through since  (v0.16.41).

        The agent loops canonicalize tool arguments server-side BEFORE the
        policy/canary/approval checks; the executor receives the exact dict
        the checks evaluated. Re-coercing here would reintroduce the
        bypass: a decoded value the policy never saw. Kept as a single
        choke point so any future executor-side arg transformation has ONE
        obvious place to justify itself against the canonical-form rule.
        """
        return function_args

    @staticmethod
    def _create_agent_state_copy(agent_state: AgentState):
        """Create a copy of agent state for sandbox execution."""
        agent_state_copy = agent_state.__deepcopy__()
        # Remove tools from copy to prevent nested tool execution
        agent_state_copy.tools = []
        agent_state_copy.tool_rules = []
        return agent_state_copy

    @staticmethod
    def _handle_execution_error(
        exception: Exception,
        function_name: str,
        stderr: str,
    ) -> ToolExecutionResult:
        """Handle tool execution errors."""
        error_message = get_friendly_error_msg(
            function_name=function_name, exception_name=type(exception).__name__, exception_message=str(exception)
        )
        return ToolExecutionResult(
            status="error",
            func_return=error_message,
            stderr=[stderr],
        )
