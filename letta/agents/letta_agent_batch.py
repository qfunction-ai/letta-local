import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, List, Optional, Sequence, Tuple, Union

from aiomultiprocess import Pool
from anthropic.types.beta.messages import BetaMessageBatchCanceledResult, BetaMessageBatchErroredResult, BetaMessageBatchSucceededResult

from letta.agents.base_agent import BaseAgent
from letta.agents.helpers import _prepare_in_context_messages_async
from letta.constants import DEFAULT_MAX_STEPS
from letta.helpers import ToolRulesSolver
from letta.helpers.datetime_helpers import get_utc_time
from letta.helpers.step_ceiling import clamp_max_steps
from letta.helpers.tool_execution_helper import enable_strict_mode
from letta.jobs.types import RequestStatusUpdateInfo, StepStatusUpdateInfo
from letta.llm_api.cut_off import why_the_answer_was_cut_off
from letta.llm_api.llm_client import LLMClient
from letta.llm_api.tool_call_arguments import UNREADABLE_ARGUMENTS, UNREADABLE_RESULT, read_tool_call_arguments
from letta.local_llm.constants import INNER_THOUGHTS_KWARG
from letta.log import get_logger
from letta.otel.tracing import log_event, trace_method
from letta.schemas.agent import AgentState
from letta.schemas.enums import AgentStepStatus, JobStatus, MessageStreamStatus, ProviderType, SandboxType, ToolType
from letta.schemas.job import JobUpdate
from letta.schemas.letta_message import LegacyLettaMessage, LettaMessage
from letta.schemas.letta_message_content import OmittedReasoningContent, ReasoningContent, RedactedReasoningContent, TextContent
from letta.schemas.letta_request import LettaBatchRequest
from letta.schemas.letta_response import LettaBatchResponse, LettaResponse
from letta.schemas.llm_batch_job import AgentStepState, LLMBatchItem
from letta.schemas.message import Message, MessageCreate
from letta.schemas.openai.chat_completion_response import ToolCall as OpenAIToolCall
from letta.schemas.sandbox_config import SandboxConfig
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.schemas.user import User
from letta.security.block_text import decode_block_text
from letta.security.block_writer import AgentToolWriter
from letta.server.rest_api.utils import create_heartbeat_system_message, create_letta_messages_from_llm_response
from letta.services.agent_manager import AgentManager
from letta.services.block_manager import BlockManager
from letta.services.job_manager import JobManager
from letta.services.llm_batch_manager import LLMBatchManager
from letta.services.message_manager import MessageManager
from letta.services.passage_manager import PassageManager
from letta.services.sandbox_config_manager import SandboxConfigManager
from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager
from letta.settings import tool_settings

logger = get_logger(__name__)


@dataclass
class ToolExecutionParams:
    agent_id: str
    tool_call_name: str
    tool_args: Dict[str, Any]
    agent_state: AgentState
    actor: User
    sbx_config: SandboxConfig
    sbx_env_vars: Dict[str, Any]
    attribution: Any = None


@dataclass
class _ResumeContext:
    batch_items: List[LLMBatchItem]
    agent_ids: List[str]
    agent_state_map: Dict[str, AgentState]
    provider_results: Dict[str, Any]
    tool_call_name_map: Dict[str, str]
    tool_call_args_map: Dict[str, Dict[str, Any]]
    should_continue_map: Dict[str, bool]
    request_status_updates: List[RequestStatusUpdateInfo]


async def _policy_gate_for(params: ToolExecutionParams, target_tool) -> tuple[Optional[str], dict]:
    """Evaluate the agent's tool-call policy for one batch tool call.

    Same path as the interactive loop: the same fail-closed loader, the
    same argument canonicalization, the same check, the agent's
    requires_approval tool rules, and its opt-in argument validation —
    one shared implementation with the per-agent run endpoint.
    Returns (refusal_reason, canonical_args): refusal_reason is None
    when the call is allowed, otherwise a human-readable policy message,
    and the tool must not run.
    """
    from letta.security.direct_tool_policy import evaluate_direct_tool_call

    outcome, reason, canonical_args = await evaluate_direct_tool_call(
        params.agent_state, params.actor, target_tool, params.tool_call_name, params.tool_args,
        direct_attribution=getattr(params, "attribution", None),
    )
    return (reason if outcome != "allow" else None), canonical_args


async def execute_tool_wrapper(params: ToolExecutionParams) -> tuple[str, ToolExecutionResult]:
    """
    Executes the tool in an out‑of‑process worker and returns:
        (agent_id, (tool_result:str, success_flag:bool))
    """
    from letta.schemas.tool_execution_result import ToolExecutionResult

    # locate the tool on the agent
    target_tool = next((t for t in params.agent_state.tools if t.name == params.tool_call_name), None)
    if not target_tool:
        return params.agent_id, ToolExecutionResult(func_return=f"Tool not found: {params.tool_call_name}", status="error")

    # The batch resume path is an execution path into the agent's tools,
    # so the agent's tool-call policy applies per call, exactly as in the
    # interactive loop.
    try:
        refusal, canonical_args = await _policy_gate_for(params, target_tool)
    except Exception as e:
        # The model sees a fixed refusal; the exception detail is logged
        # server-side, never returned.
        logger.error(f"Policy gate failed for {params.tool_call_name!r} on {params.agent_id}: {type(e).__name__}")
        return params.agent_id, ToolExecutionResult(
            func_return=f"Tool '{params.tool_call_name}' was refused by the security policy.",
            status="error",
        )
    if refusal is not None:
        return params.agent_id, ToolExecutionResult(func_return=refusal, status="error")

    try:
        mgr = ToolExecutionManager(
            agent_state=params.agent_state,
            actor=params.actor,
            sandbox_config=params.sbx_config,
            sandbox_env_vars=params.sbx_env_vars,
            attribution=getattr(params, "attribution", None),
        )
        tool_execution_result = await mgr.execute_tool_async(
            function_name=params.tool_call_name,
            function_args=canonical_args,
            tool=target_tool,
        )
        return params.agent_id, tool_execution_result
    except Exception as e:
        # The model sees a fixed failure message; the exception detail is
        # logged server-side, never returned.
        logger.error(f"Tool execution failed for {params.tool_call_name!r} on {params.agent_id}: {type(e).__name__}")
        return params.agent_id, ToolExecutionResult(func_return=f"Tool '{params.tool_call_name}' failed to execute.", status="error")


def batch_wall_clock_decision(job_metadata: Optional[dict], limit: Optional[int]) -> Optional[str]:
    """The wall-clock decision for one batch resume, made at its START
    from the accumulated compute seconds on the job's metadata (this
    resume's own time is added at its end). Returns the tripped reason
    string, or None when the run may continue. Provider queue time never
    enters the total, so it cannot trip the limit."""
    if limit is None or limit <= 0:
        return None
    metadata = job_metadata or {}
    spent = float(metadata.get("run_compute_seconds", 0.0))
    if spent > limit:
        return f"wall_clock:run_wall_clock_seconds={limit} compute_seconds={spent:.1f}s"
    return None


# TODO: Limitations ->
# TODO: Only works with anthropic for now
class LettaAgentBatch(BaseAgent):
    def __init__(
        self,
        message_manager: MessageManager,
        agent_manager: AgentManager,
        block_manager: BlockManager,
        passage_manager: PassageManager,
        batch_manager: LLMBatchManager,
        sandbox_config_manager: SandboxConfigManager,
        job_manager: JobManager,
        actor: User,
        max_steps: int = DEFAULT_MAX_STEPS,
        principal_id: Optional[str] = None,
        attribution=None,
    ):
        self.message_manager = message_manager
        self.agent_manager = agent_manager
        self.block_manager = block_manager
        self.passage_manager = passage_manager
        self.batch_manager = batch_manager
        self.sandbox_config_manager = sandbox_config_manager
        self.job_manager = job_manager
        self.actor = actor
        self.attribution = attribution
        self.max_steps = clamp_max_steps(max_steps)
        self.client_skills: list = []
        # fork-local observability/security attributes: the base class init
        # is not called on this path, so initialize them here as well
        from letta.security import agent_security as _sec
        _sec.init_agent_attributes(self)
        # the principal that enqueued this batch; the scheduler resume reads
        # it to stop the work when the app is revoked or detached
        self.principal_id = principal_id

    @trace_method
    async def step_until_request(
        self,
        batch_requests: List[LettaBatchRequest],
        letta_batch_job_id: str,
        agent_step_state_mapping: Optional[Dict[str, AgentStepState]] = None,
    ) -> LettaBatchResponse:
        """Carry out agent steps until the LLM request is sent."""
        log_event(name="validate_inputs")
        if not batch_requests:
            raise ValueError("Empty list of batch_requests passed in!")
        if agent_step_state_mapping is None:
            agent_step_state_mapping = {}

        log_event(name="load_and_prepare_agents")
        # prepares (1) agent states, (2) step states, (3) LLMBatchItems (4) message batch_item_ids (5) messages per agent (6) tools per agent

        agent_messages_mapping: dict[str, list[Message]] = {}
        agent_tools_mapping: dict[str, list[dict]] = {}
        # TODO: This isn't optimal, moving fast - prone to bugs because we pass around this half formed pydantic object
        agent_batch_item_mapping: dict[str, LLMBatchItem] = {}

        # fetch agent states in batch
        agent_mapping = {
            agent_state.id: agent_state
            for agent_state in await self.agent_manager.get_agents_by_ids_async(
                agent_ids=[request.agent_id for request in batch_requests], include_relationships=["tools", "memory"], actor=self.actor
            )
        }

        agent_states = []
        for batch_request in batch_requests:
            agent_id = batch_request.agent_id
            agent_state = agent_mapping[agent_id]
            agent_states.append(agent_state)  # keeping this to maintain ordering, but may not be necessary

            if agent_id not in agent_step_state_mapping:
                agent_step_state_mapping[agent_id] = AgentStepState(
                    step_number=0, tool_rules_solver=ToolRulesSolver(tool_rules=agent_state.tool_rules)
                )

            llm_batch_item = LLMBatchItem(
                llm_batch_id="",  # TODO: This is hacky, it gets filled in later
                agent_id=agent_state.id,
                llm_config=agent_state.llm_config,
                request_status=JobStatus.created,
                step_status=AgentStepStatus.paused,
                step_state=agent_step_state_mapping[agent_id],
            )
            agent_batch_item_mapping[agent_id] = llm_batch_item

            # Fill in the batch_item_id for the message
            for msg in batch_request.messages:
                msg.batch_item_id = llm_batch_item.id

            agent_messages_mapping[agent_id] = await self._prepare_in_context_messages_per_agent_async(
                agent_state=agent_state, input_messages=batch_request.messages
            )

            agent_tools_mapping[agent_id] = self._prepare_tools_per_agent(agent_state, agent_step_state_mapping[agent_id].tool_rules_solver)

            # Resolve each participant's budget at preparation time
            # (typed, clamped, defaults-on). A None budget means the
            # OPERATOR disabled it — agents still enqueue; None never
            # comes from agent metadata, so no per-agent disable exists.

        log_event(name="init_llm_client")
        llm_client = LLMClient.create(
            provider_type=agent_states[0].llm_config.model_endpoint_type,
            put_inner_thoughts_first=True,
            actor=self.actor,
        )
        agent_llm_config_mapping = {s.id: s.llm_config for s in agent_states}

        log_event(name="send_llm_batch_request")
        batch_response = await llm_client.send_llm_batch_request_async(
            agent_type=agent_states[0].agent_type,
            agent_messages_mapping=agent_messages_mapping,
            agent_tools_mapping=agent_tools_mapping,
            agent_llm_config_mapping=agent_llm_config_mapping,
        )

        log_event(name="persist_llm_batch_job")
        llm_batch_job = await self.batch_manager.create_llm_batch_job_async(
            llm_provider=ProviderType.anthropic,  # TODO: Expand to more providers
            create_batch_response=batch_response,
            actor=self.actor,
            status=JobStatus.running,
            letta_batch_job_id=letta_batch_job_id,
            principal_id=self.principal_id,
        )

        log_event(name="prepare_batch_items")
        batch_items = []
        for state in agent_states:
            llm_batch_item = agent_batch_item_mapping[state.id]
            # TODO This is hacky
            llm_batch_item.llm_batch_id = llm_batch_job.id
            batch_items.append(llm_batch_item)

        if batch_items:
            log_event(name="bulk_create_batch_items")
            await self.batch_manager.create_llm_batch_items_bulk_async(batch_items, actor=self.actor)

        log_event(name="return_batch_response")
        return LettaBatchResponse(
            letta_batch_id=llm_batch_job.letta_batch_job_id,
            last_llm_batch_id=llm_batch_job.id,
            status=llm_batch_job.status,
            agent_count=len(agent_states),
            last_polled_at=get_utc_time(),
            created_at=llm_batch_job.created_at,
        )

    @trace_method
    async def resume_step_after_request(self, letta_batch_id: str, llm_batch_id: str) -> LettaBatchResponse:
        log_event(name="load_context")
        llm_batch_job = await self.batch_manager.get_llm_batch_job_by_id_async(llm_batch_id=llm_batch_id, actor=self.actor)

        # The batch run is wall-clock bounded on OUR compute only: the
        # accumulated total lives on the letta job's metadata and is
        # checked at the START of each resume; this resume's own compute
        # is added at the END (in a finally, so a failed resume still
        # pays for its time). Provider queue time (which can legitimately
        # take hours) never counts. A tripped limit fails the job with
        # the budget reason instead of marking it completed.
        import time as _time

        from letta.security import agent_security as _sec
        from letta.settings import settings

        _resume_started = _time.monotonic()
        _letta_job = await self.job_manager.get_job_by_id_async(job_id=letta_batch_id, actor=self.actor)
        _job_metadata = dict(getattr(_letta_job, "metadata", None) or {})
        _spent_before = float(_job_metadata.get("run_compute_seconds", 0.0))
        _limit = settings.run_wall_clock_seconds if settings.run_wall_clock_seconds and settings.run_wall_clock_seconds > 0 else None

        _tripped = batch_wall_clock_decision(_job_metadata, _limit)
        if _tripped is not None:
            reason = _tripped
            self.logger.warning(f"Run wall clock budget exceeded for batch {letta_batch_id}: {reason}")
            await _sec.audit_run_limit_trip(self, f"batch={letta_batch_id} {reason}")
            _job_metadata["run_limit_tripped"] = reason
            _job_metadata["run_limit_kind"] = "wall_clock"
            await self.job_manager.update_job_by_id_async(
                job_id=letta_batch_id, job_update=JobUpdate(status=JobStatus.failed, metadata=_job_metadata), actor=self.actor
            )
            return LettaBatchResponse(
                letta_batch_id=llm_batch_job.letta_batch_job_id,
                last_llm_batch_id=llm_batch_job.id,
                status=llm_batch_job.status,
                agent_count=0,
                last_polled_at=get_utc_time(),
                created_at=llm_batch_job.created_at,
            )

        try:
            return await self._resume_step_after_request_checked(
                letta_batch_id, llm_batch_id, llm_batch_job, _resume_started, _job_metadata, _limit
            )
        finally:
            if _limit is not None:
                _job_metadata["run_compute_seconds"] = _spent_before + (_time.monotonic() - _resume_started)
                try:
                    await self.job_manager.update_job_by_id_async(job_id=letta_batch_id, job_update=JobUpdate(metadata=_job_metadata), actor=self.actor)
                except Exception:
                    self.logger.warning("failed to persist the batch compute clock")

    async def _resume_step_after_request_checked(
        self, letta_batch_id: str, llm_batch_id: str, llm_batch_job, _resume_started, _job_metadata, _limit
    ) -> LettaBatchResponse:
        ctx = await self._collect_resume_context(llm_batch_id)

        log_event(name="update_statuses")
        await self._update_request_statuses_async(ctx.request_status_updates)

        log_event(name="exec_tools")
        exec_results = await self._execute_tools(ctx)

        log_event(name="persist_messages")
        msg_map = await self._persist_tool_messages(exec_results, ctx)

        log_event(name="mark_steps_done")
        await self._mark_steps_complete_async(llm_batch_id, ctx.agent_ids)

        log_event(name="prepare_next")
        next_reqs, next_step_state = await self._prepare_next_iteration_async(exec_results, ctx, msg_map)
        if len(next_reqs) == 0:
            await self.job_manager.update_job_by_id_async(
                job_id=letta_batch_id, job_update=JobUpdate(status=JobStatus.completed), actor=self.actor
            )
            return LettaBatchResponse(
                letta_batch_id=llm_batch_job.letta_batch_job_id,
                last_llm_batch_id=llm_batch_job.id,
                status=JobStatus.completed,
                agent_count=len(ctx.agent_ids),
                last_polled_at=get_utc_time(),
                created_at=llm_batch_job.created_at,
            )

        return await self.step_until_request(
            batch_requests=next_reqs,
            letta_batch_job_id=letta_batch_id,
            agent_step_state_mapping=next_step_state,
        )

    @trace_method
    async def _collect_resume_context(self, llm_batch_id: str) -> _ResumeContext:
        """
        Collect context for resuming operations from completed batch items.

        Args:
            llm_batch_id: The ID of the batch to collect context for

        Returns:
            _ResumeContext object containing all necessary data for resumption
        """
        # Fetch only completed batch items
        batch_items = await self.batch_manager.list_llm_batch_items_async(llm_batch_id=llm_batch_id, request_status=JobStatus.completed)

        # Exit early if no items to process
        if not batch_items:
            return _ResumeContext(
                batch_items=[],
                agent_ids=[],
                agent_state_map={},
                provider_results={},
                tool_call_name_map={},
                tool_call_args_map={},
                should_continue_map={},
                request_status_updates=[],
            )

        # Extract agent IDs and organize items by agent ID
        agent_ids = [item.agent_id for item in batch_items]
        batch_item_map = {item.agent_id: item for item in batch_items}

        # Collect provider results
        provider_results = {item.agent_id: item.batch_request_result.result for item in batch_items}

        # Fetch agent states in a single call
        agent_states = await self.agent_manager.get_agents_by_ids_async(
            agent_ids=agent_ids, include_relationships=["tools", "memory"], actor=self.actor
        )
        agent_state_map = {agent.id: agent for agent in agent_states}

        # Process each agent's results
        tool_call_results = await self._process_agent_results(
            agent_ids=agent_ids, batch_item_map=batch_item_map, provider_results=provider_results, llm_batch_id=llm_batch_id
        )

        return _ResumeContext(
            batch_items=batch_items,
            agent_ids=agent_ids,
            agent_state_map=agent_state_map,
            provider_results=provider_results,
            tool_call_name_map=tool_call_results.name_map,
            tool_call_args_map=tool_call_results.args_map,
            should_continue_map=tool_call_results.cont_map,
            request_status_updates=tool_call_results.status_updates,
        )

    async def _process_agent_results(self, agent_ids, batch_item_map, provider_results, llm_batch_id):
        """
        Process the results for each agent, extracting tool calls and determining continuation status.

        Returns:
            A namedtuple containing name_map, args_map, cont_map, and status_updates
        """
        from collections import namedtuple

        ToolCallResults = namedtuple("ToolCallResults", ["name_map", "args_map", "cont_map", "status_updates"])

        name_map, args_map, cont_map = {}, {}, {}
        request_status_updates = []

        for aid in agent_ids:
            item = batch_item_map[aid]
            result = provider_results[aid]

            # Determine job status based on result type
            status = self._determine_job_status(result)
            request_status_updates.append(RequestStatusUpdateInfo(llm_batch_id=llm_batch_id, agent_id=aid, request_status=status))

            # Process tool calls
            name, args, cont = await self._extract_tool_call_from_result(item, result)
            name_map[aid], args_map[aid], cont_map[aid] = name, args, cont

        return ToolCallResults(name_map, args_map, cont_map, request_status_updates)

    def _determine_job_status(self, result):
        """Determine job status based on result type"""
        if isinstance(result, BetaMessageBatchSucceededResult):
            return JobStatus.completed
        elif isinstance(result, BetaMessageBatchErroredResult):
            return JobStatus.failed
        elif isinstance(result, BetaMessageBatchCanceledResult):
            return JobStatus.cancelled
        else:
            return JobStatus.expired

    async def _extract_tool_call_from_result(self, item, result):
        """Extract tool call information from a result"""
        llm_client = LLMClient.create(
            provider_type=item.llm_config.model_endpoint_type,
            put_inner_thoughts_first=True,
            actor=self.actor,
        )

        # If result isn't a successful type, we can't extract a tool call
        if not isinstance(result, BetaMessageBatchSucceededResult):
            return None, None, False

        response = await llm_client.convert_response_to_chat_completion(
            response_data=result.message.model_dump(), input_messages=[], llm_config=item.llm_config
        )
        tool_call = response.choices[0].message.tool_calls[0]

        the_arguments = read_tool_call_arguments(tool_call.function.arguments, may_be_empty=True)
        if the_arguments is None or why_the_answer_was_cut_off(response.choices[0].finish_reason):
            logger.warning("A tool call was cut off or can't be read. The call does not run.")
            return tool_call.function.name, dict(UNREADABLE_ARGUMENTS), False

        return self._extract_tool_call_and_decide_continue(tool_call, item.step_state)

    async def _update_request_statuses_async(self, updates: List[RequestStatusUpdateInfo]) -> None:
        if updates:
            await self.batch_manager.bulk_update_llm_batch_items_request_status_by_agent_async(updates=updates)

    async def _build_sandbox(self) -> Tuple[SandboxConfig, Dict[str, Any]]:
        sbx_type = SandboxType.E2B if tool_settings.e2b_api_key else SandboxType.LOCAL
        cfg = await self.sandbox_config_manager.get_or_create_default_sandbox_config_async(sandbox_type=sbx_type, actor=self.actor)
        env = await self.sandbox_config_manager.get_sandbox_env_vars_as_dict_async(cfg.id, actor=self.actor, limit=100)
        return cfg, env

    @trace_method
    async def _execute_tools(self, ctx: _ResumeContext) -> Sequence[tuple[str, ToolExecutionResult]]:
        sbx_cfg, sbx_env = await self._build_sandbox()
        rethink_memory_tool_name = "rethink_memory"
        tool_params = []
        # TODO: This is a special case - we need to think about how to generalize this
        # TODO: Rethink memory is a common op that is easily batchable, so we pull this logic out
        rethink_memory_params = []
        refused: List[Tuple[str, ToolExecutionResult]] = []
        for aid in ctx.agent_ids:
            if ctx.tool_call_args_map[aid] == UNREADABLE_ARGUMENTS:
                refused.append((aid, ToolExecutionResult(func_return=UNREADABLE_RESULT, status="error")))
                continue
            param = ToolExecutionParams(
                agent_id=aid,
                tool_call_name=ctx.tool_call_name_map[aid],
                tool_args=ctx.tool_call_args_map[aid],
                agent_state=ctx.agent_state_map[aid],
                actor=self.actor,
                sbx_config=sbx_cfg,
                sbx_env_vars=sbx_env,
                attribution=self.attribution,
            )

            if ctx.tool_call_name_map[aid] == rethink_memory_tool_name:
                rethink_memory_params.append(param)
            else:
                tool_params.append(param)

        # Both groups run through this resume path; neither may bypass the
        # other group's results. Run the memory-write group through the
        # same per-call policy gate as everything else, and collect every
        # result before returning.
        results: List[Tuple[str, ToolExecutionResult]] = refused
        if rethink_memory_params:
            results.extend(await self._bulk_rethink_memory_async(rethink_memory_params))
        if tool_params:
            async with Pool() as pool:
                results.extend(await pool.map(execute_tool_wrapper, tool_params))
        return results

    @trace_method
    async def _batch_writer_may_write(self, block, agent_id: str) -> bool:
        """Whether this agent may write the block.

        The SAME guard the non-batch path uses (the owner check against
        the DB-loaded block), so a batch and a single write agree on who
        may write what. The guard raises on refusal; here the refusal is
        turned into the caller's error result, and the denial event is
        recorded by the guard itself.
        """
        from letta.security.block_owner_guard import check_tool_write_allowed
        from letta.security.block_writer import AgentToolWriter

        writer = AgentToolWriter(agent_id=agent_id)
        from letta.server import db as _db_module

        db_registry = _db_module.db_registry

        try:
            async with db_registry.async_session() as session:
                from sqlalchemy import select

                from letta.orm.block import Block as BlockModel

                db_block = (
                    await session.execute(select(BlockModel).where(BlockModel.id == block.id))
                ).scalar_one_or_none()
                if db_block is None:
                    # The block is NOT in the database - so the
                    # pre-check cannot see it, and it cannot say
                    # anything about who may write it. That is the
                    # UNKNOWN case, not a refusal: the bulk update's
                    # own guard is the authority, and it re-checks
                    # every write. Refusing here would refuse a
                    # write the authority would have allowed.
                    logger.warning("The batch write pre-check could not find the block; the bulk update's guard decides")
                    return None
                await check_tool_write_allowed(session, db_block, writer, tool_name="batch_update")
        except ValueError:
            # the guard refused: this writer may not write this block
            return False
        except Exception:
            # An unexpected failure is neither a permission nor a
            # refusal: the pre-check is a FAST PATH, and the bulk
            # update's own guard (which re-checks every write with the
            # per-entry writer) is the authority. The write goes there
            # and the authority decides.
            #
            # What the pre-check must never do is claim "may write" on
            # an unknown failure - so the unknown case is UNKNOWN, and
            # the caller treats it as "let the authority decide".
            logger.exception("The batch write pre-check could not decide; the bulk update's guard decides")
            return None
        return True

    async def _bulk_rethink_memory_async(self, params: List[ToolExecutionParams]) -> Sequence[tuple[str, ToolExecutionResult]]:
        # the batch path bypasses the tool executor: decode block-text
        # arguments here so the stored values are the decoded form
        params = [
            ToolExecutionParams(
                agent_id=param.agent_id,
                tool_call_name=param.tool_call_name,
                tool_args={k: decode_block_text(v) if isinstance(v, str) else v for k, v in (param.tool_args or {}).items()},
                agent_state=param.agent_state,
                actor=param.actor,
                sbx_config=param.sbx_config,
                sbx_env_vars=param.sbx_env_vars,
                attribution=param.attribution,
            )
            for param in params
        ]
        updates = {}
        queued_positions = {}
        entry_writers = {}
        # the entries whose pre-check could NOT decide: they go to the
        # bulk guard on their own, so the owner's queued write survives
        unknown_writes = []
        result = []
        for param in params:
            # The memory-write path applies the agent's tool-call policy
            # per call, exactly like the worker path: same gate, and the
            # tool must be attached to the agent.
            target_tool = next((t for t in param.agent_state.tools if t.name == param.tool_call_name), None)
            if not target_tool:
                result.append(
                    (param.agent_id, ToolExecutionResult(func_return=f"Tool not found: {param.tool_call_name}", status="error"))
                )
                continue
            try:
                from letta.security.direct_tool_policy import evaluate_direct_tool_call

                outcome, reason, canonical_args = await evaluate_direct_tool_call(
                    param.agent_state, param.actor, target_tool, param.tool_call_name, param.tool_args, direct_attribution=getattr(self, "attribution", None)
                )
            except Exception as e:
                logger.error(f"Policy gate failed for {param.tool_call_name!r} on {param.agent_id}: {type(e).__name__}")
                result.append(
                    (
                        param.agent_id,
                        ToolExecutionResult(func_return=f"Tool '{param.tool_call_name}' was refused by the security policy.", status="error"),
                    )
                )
                continue
            if outcome != "allow":
                result.append((param.agent_id, ToolExecutionResult(func_return=reason, status="error")))
                continue

            # One malformed call must not abort the whole resume: each
            # failure mode becomes an error result for that agent and the
            # remaining calls still apply their updates.
            if "new_memory" not in canonical_args or "target_block_label" not in canonical_args:
                result.append(
                    (
                        param.agent_id,
                        ToolExecutionResult(func_return="The memory update is missing required arguments.", status="error"),
                    )
                )
                continue

            # Find the block id/update
            try:
                target_block = param.agent_state.memory.get_block(label=canonical_args.get("target_block_label"))
            except Exception:
                result.append(
                    (
                        param.agent_id,
                        ToolExecutionResult(func_return="The memory update names a block that does not exist.", status="error"),
                    )
                )
                continue
            if target_block.read_only:
                result.append(
                    (
                        param.agent_id,
                        ToolExecutionResult(func_return="The target block is read-only and cannot be updated.", status="error"),
                    )
                )
                continue

            new_value = canonical_args.get("new_memory")
            if not isinstance(new_value, str):
                result.append(
                    (param.agent_id, ToolExecutionResult(func_return="The memory update must be text.", status="error"))
                )
                continue
            block_limit = getattr(target_block, "limit", None)
            if block_limit is not None and len(new_value) > block_limit:
                result.append(
                    (
                        param.agent_id,
                        ToolExecutionResult(func_return="The memory update exceeds the block's size limit.", status="error"),
                    )
                )
                continue

            block_id = target_block.id

            # The OWNER check runs BEFORE the supersede step. A caller
            # that may not write the block cannot supersede the owner's
            # queued update either: "the last call to a block wins" is a
            # statement about permitted writers, not about whoever
            # called last. Without this, a later non-owner call marks
            # the owner's queued update as superseded (an error) while
            # its own write is refused in the bulk update - the owner's
            # write is lost and the non-owner sees "success".
            may_write = await self._batch_writer_may_write(target_block, param.agent_id)
            if may_write is False:
                result.append(
                    (
                        param.agent_id,
                        ToolExecutionResult(
                            func_return=(
                                f"Write refused: agent {param.agent_id} does not own the block "
                                f"'{target_block.label}' and is not its sleeptime companion."
                            ),
                            status="error",
                        ),
                    )
                )
                continue

            # The last call to a block in this resume wins. An earlier
            # queued call for the same block is refused, naming the call
            # that superseded it, in either arrival order.
            #
            # But only when this caller MAY write: the supersede step
            # is a decision about who may write, and an unknown
            # pre-check has not made one. So an unknown skips the
            # supersede step and lets the bulk update's own guard
            # decide - otherwise the owner's queued update is marked
            # superseded (an error) before the guard refuses this
            # write, and the owner's write is lost.
            # The last call to a block in this resume wins - but only
            # when this caller MAY write. The supersede step is a
            # decision about who may write, and an unknown pre-check
            # has not made one: an unknown neither supersedes the
            # owner's queued call nor replaces its value. It goes to
            # the bulk guard on its own, and the guard re-checks the
            # ownership.
            if may_write is not False and may_write is not None and block_id in queued_positions:
                earlier_position = queued_positions[block_id]
                earlier_agent_id, _earlier = result[earlier_position]
                result[earlier_position] = (
                    earlier_agent_id,
                    ToolExecutionResult(
                        func_return=(
                            f"This memory update was superseded by a later call to the same block "
                            f"from agent {param.agent_id}."
                        ),
                        status="error",
                    ),
                )

            # TODO: This is quite ugly and confusing - this is mostly to align with the returns of other tools
            position = len(result)
            result.append((param.agent_id, ToolExecutionResult(status="success")))

            if may_write is None:
                # The pre-check could NOT decide (it raised), so
                # THIS entry's result is NOT decided here: it is
                # decided by the bulk guard, which runs below. The
                # placeholder is a FAILURE until the guard says
                # otherwise - a caller whose write was refused must
                # not see "success".
                # The pre-check could NOT decide (it raised). The
                # owner's queued update must survive: overwriting
                # updates[block_id] and entry_writers[block_id] here
                # would replace the owner's value with this caller's
                # and then let the bulk guard refuse it - the owner's
                # write would be lost and this caller would see
                # "success".
                #
                # So the owner's entry stays, and THIS entry goes to
                # the bulk guard on its own: the guard re-checks the
                # ownership and refuses this write if it must. The
                # guard's answer decides this entry's result.
                unknown_writes.append((block_id, new_value, param.agent_id, position))
                # the guard has not decided this entry yet, so the
                # entry's result is NOT "success"
                result[position] = (
                    param.agent_id,
                    ToolExecutionResult(
                        func_return="The memory update could not be saved.",
                        status="error",
                    ),
                )
            else:
                queued_positions[block_id] = position
                updates[block_id] = new_value
                # the writer for this entry is the agent whose tool call
                # produced it — the trusted id the batch worker runs under
                entry_writers[block_id] = AgentToolWriter(agent_id=param.agent_id)

        # The OWNER's queued update goes first, on its own: it is the
        # write the owner is entitled to.
        if updates:
            try:
                # the refusals are ASKED FOR here too: the real bulk
                # update skips a refused entry and returns normally, so
                # a refusal would be invisible to the caller
                refused_updates: dict = {}
                await self.block_manager.bulk_update_block_values_async(
                    updates=updates,
                    actor=self.actor,
                    entry_writers=entry_writers,
                    refused=refused_updates,
                )
                if refused_updates:
                    # the entries the guard refused report the refusal
                    for block_id in refused_updates:
                        position = queued_positions.get(block_id)
                        if position is None:
                            continue
                        agent_id, _res = result[position]
                        result[position] = (
                            agent_id,
                            ToolExecutionResult(
                                func_return="The memory update could not be saved.", status="error"
                            ),
                        )
                    logger.error(f"Bulk memory update refused for {len(refused_updates)} block(s)")
            except Exception as e:
                # Every queued update failed together: log server-side and
                # give each queued call a neutral error result. Return
                # normally so the worker-pool tool calls in the same
                # resume still run.
                logger.error(f"Bulk memory update failed for {len(updates)} block(s): {type(e).__name__}")
                for block_id, position in queued_positions.items():
                    agent_id, _res = result[position]
                    result[position] = (
                        agent_id,
                        ToolExecutionResult(func_return="The memory update could not be saved.", status="error"),
                    )
                # the entries whose pre-check could not decide report
                # an error too: their writes never happened, so leaving
                # them as "success" would claim a write that was not
                # made
                for _block_id, _new_value, agent_id, position in unknown_writes:
                    result[position] = (
                        agent_id,
                        ToolExecutionResult(func_return="The memory update could not be saved.", status="error"),
                    )
                return result

        # The entries whose pre-check could NOT decide go to the bulk
        # guard ON THEIR OWN, and AFTER the owner's queued write: the
        # guard re-checks the ownership and refuses the write if it
        # must. So the owner's write is applied, and this caller's
        # entry is either refused (the owner keeps the block) or
        # allowed (the guard says this caller may write).
        #
        # The ORDER, exactly: the owner's queued write is applied
        # FIRST, and the unknown entries follow - one at a time, in the
        # order they arrived (the list is already in that order, so
        # there is nothing to sort). Among the unknown entries for a
        # block, the LAST arrival is the one that lands, and it lands
        # after the owner's write.
        for block_id, new_value, agent_id, position in unknown_writes:
            try:
                # The refusal is ASKED FOR: the real bulk update skips a
                # refused entry and returns normally, so without this
                # the entry would report "success" for a write the
                # guard refused.
                refused: dict = {}
                await self.block_manager.bulk_update_block_values_async(
                    updates={block_id: new_value},
                    actor=self.actor,
                    entry_writers={block_id: AgentToolWriter(agent_id=agent_id)},
                    refused=refused,
                )
                if block_id in refused:
                    # the guard refused this write
                    logger.error(f"Memory update for block {block_id} was refused: the ownership check refused it")
                    result[position] = (
                        agent_id,
                        ToolExecutionResult(func_return="The memory update could not be saved.", status="error"),
                    )
                    continue
                # the guard accepted this write
                result[position] = (agent_id, ToolExecutionResult(status="success"))
            except Exception as e:
                # the guard refused this write (or the write failed):
                # the entry reports the refusal, and the owner's
                # queued write is unaffected
                # the TYPE, not the exception: the message may carry
                # the tool's text, and the value that was refused
                logger.error(f"Memory update for block {block_id} was refused: {type(e).__name__}")
                result[position] = (
                    agent_id,
                    ToolExecutionResult(func_return="The memory update could not be saved.", status="error"),
                )

        return result

    async def _persist_tool_messages(
        self,
        exec_results: Sequence[Tuple[str, "ToolExecutionResult"]],
        ctx: _ResumeContext,
    ) -> Dict[str, List[Message]]:
        # TODO: This is redundant, we should have this ready on the ctx
        # TODO: I am doing it quick and dirty for now
        agent_item_map: Dict[str, LLMBatchItem] = {item.agent_id: item for item in ctx.batch_items}

        msg_map: Dict[str, List[Message]] = {}
        for aid, tool_exec_result in exec_results:
            msgs = self._create_tool_call_messages(
                llm_batch_item_id=agent_item_map[aid].id,
                agent_state=ctx.agent_state_map[aid],
                tool_call_name=ctx.tool_call_name_map[aid],
                tool_call_args=ctx.tool_call_args_map[aid],
                tool_exec_result=tool_exec_result.func_return,
                success_flag=tool_exec_result.success_flag,
                tool_exec_result_obj=tool_exec_result,
                reasoning_content=None,
            )
            msg_map[aid] = msgs
        # flatten & persist
        await self.message_manager.create_many_messages_async([m for msgs in msg_map.values() for m in msgs], actor=self.actor)
        return msg_map

    async def _mark_steps_complete_async(self, llm_batch_id: str, agent_ids: List[str]) -> None:
        updates = [
            StepStatusUpdateInfo(llm_batch_id=llm_batch_id, agent_id=aid, step_status=AgentStepStatus.completed) for aid in agent_ids
        ]
        await self.batch_manager.bulk_update_llm_batch_items_step_status_by_agent_async(updates)

    async def _prepare_next_iteration_async(
        self,
        exec_results: Sequence[Tuple[str, "ToolExecutionResult"]],
        ctx: _ResumeContext,
        msg_map: Dict[str, List[Message]],
    ) -> Tuple[List[LettaBatchRequest], Dict[str, AgentStepState]]:
        # who continues?
        continues = [agent_id for agent_id, cont in ctx.should_continue_map.items() if cont]

        success_flag_map = {aid: result.success_flag for aid, result in exec_results}

        batch_reqs: List[LettaBatchRequest] = []
        for agent_id in continues:
            heartbeat = create_heartbeat_system_message(
                agent_id=agent_id,
                model=ctx.agent_state_map[agent_id].llm_config.model,
                function_call_success=success_flag_map[agent_id],
                timezone=ctx.agent_state_map[agent_id].timezone,
            )
            batch_reqs.append(
                LettaBatchRequest(
                    agent_id=agent_id,
                    messages=[MessageCreate.model_validate(heartbeat.model_dump(include={"role", "content", "name", "otid"}))],
                )
            )

        # extend in‑context ids when necessary
        for agent_id, new_msgs in msg_map.items():
            ast = ctx.agent_state_map[agent_id]
            if not ast.message_buffer_autoclear:
                await self.agent_manager.update_message_ids_async(
                    agent_id=agent_id,
                    message_ids=ast.message_ids + [m.id for m in new_msgs],
                    actor=self.actor,
                )

        # bump step number
        step_map = {
            item.agent_id: item.step_state.model_copy(update={"step_number": item.step_state.step_number + 1}) for item in ctx.batch_items
        }
        return batch_reqs, step_map

    def _create_tool_call_messages(
        self,
        llm_batch_item_id: str,
        agent_state: AgentState,
        tool_call_name: str,
        tool_call_args: Dict[str, Any],
        tool_exec_result: str,
        tool_exec_result_obj: "ToolExecutionResult",
        success_flag: bool,
        reasoning_content: Optional[List[Union[TextContent, ReasoningContent, RedactedReasoningContent, OmittedReasoningContent]]] = None,
    ) -> List[Message]:
        tool_call_id = f"call_{uuid.uuid4().hex[:8]}"

        tool_call_messages = create_letta_messages_from_llm_response(
            agent_id=agent_state.id,
            model=agent_state.llm_config.model,
            function_name=tool_call_name,
            function_arguments=tool_call_args,
            tool_call_id=tool_call_id,
            function_response=tool_exec_result,
            tool_execution_result=tool_exec_result_obj,
            timezone=agent_state.timezone,
            continue_stepping=False,
            reasoning_content=reasoning_content,
            pre_computed_assistant_message_id=None,
            llm_batch_item_id=llm_batch_item_id,
        )

        return tool_call_messages

    # TODO: This is doing a lot of dict passing
    # TODO: Make the passing here typed
    def _extract_tool_call_and_decide_continue(
        self, tool_call: OpenAIToolCall, agent_step_state: AgentStepState
    ) -> Tuple[str, Dict[str, Any], bool]:
        """
        Now that streaming is done, handle the final AI response.
        This might yield additional SSE tokens if we do stalling.
        At the end, set self._continue_execution accordingly.
        """
        tool_call_name = tool_call.function.name
        # it was checked in _extract_tool_call_from_result
        tool_args = read_tool_call_arguments(tool_call.function.arguments, may_be_empty=True)

        # Get request heartbeats and coerce to bool
        request_heartbeat = tool_args.pop("request_heartbeat", False)
        # Pre-emptively pop out inner_thoughts
        tool_args.pop(INNER_THOUGHTS_KWARG, "")

        # So this is necessary, because sometimes non-structured outputs makes mistakes
        if isinstance(request_heartbeat, str):
            request_heartbeat = request_heartbeat.lower() == "true"
        else:
            request_heartbeat = bool(request_heartbeat)

        continue_stepping = request_heartbeat
        tool_rules_solver = agent_step_state.tool_rules_solver
        tool_rules_solver.register_tool_call(tool_name=tool_call_name)
        if tool_rules_solver.is_terminal_tool(tool_name=tool_call_name):
            continue_stepping = False
        elif tool_rules_solver.has_children_tools(tool_name=tool_call_name):
            continue_stepping = True
        elif tool_rules_solver.is_continue_tool(tool_name=tool_call_name):
            continue_stepping = True

        step_count = agent_step_state.step_number
        if step_count >= self.max_steps:
            logger.warning("Hit max steps, stopping agent loop prematurely.")
            continue_stepping = False

        return tool_call_name, tool_args, continue_stepping

    @staticmethod
    def _prepare_tools_per_agent(agent_state: AgentState, tool_rules_solver: ToolRulesSolver) -> List[dict]:
        # agent-to-agent messaging is disabled: the multi-agent tools are
        # never offered to the model. The type filter below keeps only
        # CUSTOM, LETTA_CORE and LETTA_MEMORY_CORE, so a custom COPY
        # imported under a multi-agent name would still pass — the name
        # check is what closes that.
        from letta.security.agent_to_agent_gate import is_multi_agent_tool_name

        tools = [t for t in agent_state.tools if t.tool_type in {ToolType.CUSTOM, ToolType.LETTA_CORE, ToolType.LETTA_MEMORY_CORE}]
        valid_tool_names = tool_rules_solver.get_allowed_tool_names(available_tools=set([t.name for t in tools]))
        return [
            enable_strict_mode(t.json_schema, strict=agent_state.llm_config.strict)
            for t in tools
            if t.name in set(valid_tool_names) and not is_multi_agent_tool_name(t.name)
        ]

    async def _prepare_in_context_messages_per_agent_async(
        self, agent_state: AgentState, input_messages: List[MessageCreate]
    ) -> List[Message]:
        current_in_context_messages, new_in_context_messages = await _prepare_in_context_messages_async(
            input_messages, agent_state, self.message_manager, self.actor, run_id=None
        )

        self.conversation_id = None
        in_context_messages = await self._rebuild_memory_async(current_in_context_messages + new_in_context_messages, agent_state)
        return in_context_messages

    # Not used in batch.
    async def step(
        self, input_messages: List[MessageCreate], max_steps: int = DEFAULT_MAX_STEPS, run_id: str | None = None
    ) -> LettaResponse:
        raise NotImplementedError

    async def step_stream(
        self, input_messages: List[MessageCreate], max_steps: int = DEFAULT_MAX_STEPS
    ) -> AsyncGenerator[Union[LettaMessage, LegacyLettaMessage, MessageStreamStatus], None]:
        raise NotImplementedError
