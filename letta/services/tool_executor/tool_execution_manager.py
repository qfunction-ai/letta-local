import asyncio
import json
import traceback
from typing import Any, ClassVar, Dict, Optional, Type

from letta.constants import FUNCTION_RETURN_VALUE_TRUNCATED
from letta.helpers.datetime_helpers import AsyncTimer
from letta.log import get_logger
from letta.otel.context import get_ctx_attributes
from letta.otel.metric_registry import MetricRegistry
from letta.otel.tracing import trace_method
from letta.schemas.agent import AgentState
from letta.schemas.enums import ToolType
from letta.schemas.sandbox_config import SandboxConfig
from letta.schemas.tool import Tool
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.schemas.user import User
from letta.services.agent_manager import AgentManager
from letta.services.block_manager import BlockManager
from letta.services.message_manager import MessageManager
from letta.services.passage_manager import PassageManager
from letta.services.run_manager import RunManager
from letta.services.tool_executor.builtin_tool_executor import LettaBuiltinToolExecutor
from letta.services.tool_executor.core_tool_executor import LettaCoreToolExecutor
from letta.services.tool_executor.files_tool_executor import LettaFileToolExecutor
from letta.services.tool_executor.mcp_tool_executor import ExternalMCPToolExecutor
from letta.services.tool_executor.sandbox_tool_executor import SandboxToolExecutor
from letta.services.tool_executor.tool_executor_base import ToolExecutor
from letta.utils import get_friendly_error_msg


class ToolExecutorFactory:
    """Factory for creating appropriate tool executors based on tool type."""

    _executor_map: ClassVar[Dict[ToolType, Type[ToolExecutor]]] = {
        ToolType.LETTA_CORE: LettaCoreToolExecutor,
        ToolType.LETTA_MEMORY_CORE: LettaCoreToolExecutor,
        ToolType.LETTA_SLEEPTIME_CORE: LettaCoreToolExecutor,
        ToolType.LETTA_MULTI_AGENT_CORE: SandboxToolExecutor,
        ToolType.LETTA_BUILTIN: LettaBuiltinToolExecutor,
        ToolType.LETTA_FILES_CORE: LettaFileToolExecutor,
        ToolType.EXTERNAL_MCP: ExternalMCPToolExecutor,
    }

    @classmethod
    def get_executor(
        cls,
        tool_type: ToolType,
        message_manager: MessageManager,
        agent_manager: AgentManager,
        block_manager: BlockManager,
        run_manager: RunManager,
        passage_manager: PassageManager,
        actor: User,
        attribution=None,
    ) -> ToolExecutor:
        """Get the appropriate executor for the given tool type. The
        attribution is REQUIRED and forwarded to the executor (the
        sandbox audit events carry it)."""
        if attribution is None:
            raise ValueError("attribution is required: the executor's audit events carry it")
        executor_class = cls._executor_map.get(tool_type, SandboxToolExecutor)
        import inspect

        accepts = inspect.signature(executor_class.__init__).parameters
        if "attribution" in accepts:
            return executor_class(
                message_manager=message_manager,
                agent_manager=agent_manager,
                block_manager=block_manager,
                run_manager=run_manager,
                passage_manager=passage_manager,
                actor=actor,
                attribution=attribution,
            )
        return executor_class(
            message_manager=message_manager,
            agent_manager=agent_manager,
            block_manager=block_manager,
            run_manager=run_manager,
            passage_manager=passage_manager,
            actor=actor,
        )


class ToolExecutionManager:
    """Manager class for tool execution operations."""

    def __init__(
        self,
        message_manager: MessageManager,
        agent_manager: AgentManager,
        block_manager: BlockManager,
        run_manager: RunManager,
        passage_manager: PassageManager,
        actor: User,
        agent_state: Optional[AgentState] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        sandbox_env_vars: Optional[Dict[str, Any]] = None,
        attribution=None,
    ):
        # the request's audit attribution — REQUIRED: the executor's
        # sandbox audit events carry it (a None would silently drop them)
        if attribution is None:
            raise ValueError("attribution is required: the executor's audit events carry it")
        self.message_manager = message_manager
        self.agent_manager = agent_manager
        self.block_manager = block_manager
        self.run_manager = run_manager
        self.passage_manager = passage_manager
        self.agent_state = agent_state
        self.attribution = attribution
        self.logger = get_logger(__name__)
        self.actor = actor
        self.sandbox_config = sandbox_config
        self.sandbox_env_vars = sandbox_env_vars

    async def _refuse_multi_agent_tool_async(self, function_name: str, tool: Tool):
        """Refuse a multi-agent tool call, in-process, before the tool
        runs. Returns the refusal result, or None when the call may
        proceed.

        The refusal is the SAME for every target — an agent in this
        organization, an agent in another organization, a nonexistent
        agent — so the response cannot be used to probe for agent ids.
        One event per call: the tool name, the reason code, the actor's
        organization and the sender's agent id. No arguments, no target
        id, no message content.
        """
        from letta.security.agent_to_agent_gate import (
            REFUSAL_MESSAGE,
            REFUSAL_REASON_CODE,
            is_multi_agent_tool,
        )

        if not is_multi_agent_tool(function_name, getattr(tool, "tool_type", None)):
            return None

        tool_name = function_name or getattr(tool, "name", None)
        try:
            from letta.security.audit import NO_API_PRINCIPAL, AuditLogger
            from letta.security.audit_helpers import log_tool_denied

            await log_tool_denied(
                AuditLogger(),
                agent_id=self.agent_state.id if self.agent_state is not None else None,
                actor=self.actor,
                tool_name=tool_name,
                reason=REFUSAL_REASON_CODE,
                step_id=None,
                run_id=None,
                attribution=getattr(self, "attribution", None) or NO_API_PRINCIPAL,
            )
        except Exception:
            pass

        result = ToolExecutionResult(
            status="error",
            func_return=REFUSAL_MESSAGE,
            agent_state=self.agent_state,
        )
        # the caller-facing named reason (the run route turns this into a
        # 403, the loop surfaces it as the tool error)
        result._refusal_reason = REFUSAL_MESSAGE
        return result

    @trace_method
    async def execute_tool_async(
        self, function_name: str, function_args: dict, tool: Tool, step_id: str | None = None
    ) -> ToolExecutionResult:
        """
        Execute a tool asynchronously and persist any state changes.
        """
        status = "error"  # set as default for tracking purposes
        try:
            # Agent-to-agent messaging is disabled: the multi-agent tools
            # are refused HERE — before approval handling, before the
            # policy check, and before any sandbox or network call. Every
            # execution path reaches this method (the v2/v3 step, the
            # per-agent tool-run route, the batch runner, the server
            # helper), so the refusal cannot be bypassed by copying a
            # tool's source: the check is on the tool's NAME and TYPE.
            refusal = await self._refuse_multi_agent_tool_async(function_name, tool)
            if refusal is not None:
                return refusal

            executor = ToolExecutorFactory.get_executor(
                tool.tool_type,
                message_manager=self.message_manager,
                agent_manager=self.agent_manager,
                block_manager=self.block_manager,
                run_manager=self.run_manager,
                passage_manager=self.passage_manager,
                actor=self.actor,
                attribution=self.attribution,
            )

            def _metrics_callback(exec_time_ms: int, exc):
                return MetricRegistry().tool_execution_time_ms_histogram.record(
                    exec_time_ms, dict(get_ctx_attributes(), **{"tool.name": tool.name})
                )

            async with AsyncTimer(callback_func=_metrics_callback):
                result = await executor.execute(
                    function_name, function_args, tool, self.actor, self.agent_state, self.sandbox_config, self.sandbox_env_vars
                )
            status = result.status

            # trim result
            # Convert to string representation, preserving dict structure when within limit
            # the one seam where any tool return enters the model
            # context (built-in, MCP, custom, run_code, multi-agent and
            # search all funnel through the manager) — normalize before
            # the return is packaged. Dicts are normalized recursively
            # (keys and values) and KEEP their type; json.dumps is only
            # used for the length check.
            from letta.security.hidden_unicode import normalize_and_audit, normalize_structure_and_audit

            organization_id = getattr(self.actor, "organization_id", None)
            agent_id = self.agent_state.id if self.agent_state is not None else None
            if isinstance(result.func_return, dict):
                result.func_return = await normalize_structure_and_audit(
                    result.func_return,
                    self.attribution,
                    seam='tool_return',
                    organization_id=organization_id,
                    agent_id=agent_id,
                    audit_key=agent_id,
                )
            elif isinstance(result.func_return, list):
                result.func_return = await normalize_structure_and_audit(
                    result.func_return,
                    self.attribution,
                    seam='tool_return',
                    organization_id=organization_id,
                    agent_id=agent_id,
                    audit_key=agent_id,
                )
            elif isinstance(result.func_return, str):
                normalized = await normalize_and_audit(
                    result.func_return,
                    self.attribution,
                    seam='tool_return',
                    organization_id=organization_id,
                    agent_id=agent_id,
                    audit_key=agent_id,
                )
                if len(normalized) > tool.return_char_limit:
                    result.func_return = FUNCTION_RETURN_VALUE_TRUNCATED(normalized, len(normalized), tool.return_char_limit)
                else:
                    result.func_return = normalized
                return result
            elif isinstance(result.func_return, tuple):
                # normalized as a structure, like a list
                result.func_return = await normalize_structure_and_audit(
                    result.func_return,
                    self.attribution,
                    seam='tool_return',
                    organization_id=organization_id,
                    agent_id=agent_id,
                    audit_key=agent_id,
                )
            elif result.func_return is None or isinstance(result.func_return, (bool, int, float)):
                # these scalars cannot carry hidden characters — keep
                # their type
                return result
            else:
                # anything else: as before — stringify, normalize, cap
                normalized = await normalize_and_audit(
                    str(result.func_return),
                    self.attribution,
                    seam='tool_return',
                    organization_id=organization_id,
                    agent_id=agent_id,
                    audit_key=agent_id,
                )
                if len(normalized) > tool.return_char_limit:
                    result.func_return = FUNCTION_RETURN_VALUE_TRUNCATED(normalized, len(normalized), tool.return_char_limit)
                else:
                    result.func_return = normalized
                return result
            return_str = json.dumps(result.func_return, ensure_ascii=False)
            if len(return_str) > tool.return_char_limit:
                result.func_return = FUNCTION_RETURN_VALUE_TRUNCATED(return_str, len(return_str), tool.return_char_limit)
            return result

        except asyncio.CancelledError as e:
            self.logger.error(f"Aysnc cancellation error executing tool {function_name}: {str(e)}")
            error_message = get_friendly_error_msg(
                function_name=function_name,
                exception_name=type(e).__name__,
                exception_message=str(e),
            )
            return ToolExecutionResult(
                status="error",
                func_return=error_message,
                stderr=[traceback.format_exc()],
            )
        except Exception as e:
            status = "error"
            self.logger.info(f"Error executing tool {function_name}: {str(e)}")
            error_message = get_friendly_error_msg(
                function_name=function_name,
                exception_name=type(e).__name__,
                exception_message=str(e),
            )
            return ToolExecutionResult(
                status="error",
                func_return=error_message,
                stderr=[traceback.format_exc()],
            )
        finally:
            metric_attrs = {"tool.name": tool.name, "tool.execution_success": status == "success"}
            if status == "error" and step_id:
                metric_attrs["step.id"] = step_id
            MetricRegistry().tool_execution_counter.add(1, dict(get_ctx_attributes(), **metric_attrs))
