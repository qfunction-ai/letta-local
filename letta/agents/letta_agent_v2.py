import json
import uuid
from datetime import datetime
from typing import AsyncGenerator, Optional, Tuple

from opentelemetry.trace import Span

from letta.adapters.letta_llm_adapter import LettaLLMAdapter
from letta.adapters.letta_llm_request_adapter import LettaLLMRequestAdapter
from letta.adapters.letta_llm_stream_adapter import LettaLLMStreamAdapter
from letta.agents import agent_hardening as _hard
from letta.agents.base_agent_v2 import BaseAgentV2
from letta.agents.helpers import (
    _build_rule_violation_result,
    _load_last_function_response,
    _maybe_get_approval_messages,
    _pop_heartbeat,
    _prepare_in_context_messages_no_persist_async,
    generate_step_id,
)
from letta.agents.refused_calls import can_be_read, end_a_turn_of_an_older_type, takes_no_parameters, why_this_answer_was_cut_off
from letta.agents.token_budget import enforce_budget_override
from letta.constants import DEFAULT_MAX_STEPS, NON_USER_MSG_PREFIX, REQUEST_HEARTBEAT_PARAM
from letta.errors import (
    ContextWindowExceededError,
    ConversationLockLostError,
    InsufficientCreditsError,
    LLMError,
    LLMRequestStoppedError,
    in_our_own_words,
)
from letta.helpers import ToolRulesSolver
from letta.helpers.datetime_helpers import get_utc_time, get_utc_timestamp_ns, ns_to_ms
from letta.helpers.reasoning_helper import scrub_inner_thoughts_from_messages
from letta.helpers.step_ceiling import clamp_max_steps
from letta.helpers.tool_execution_helper import enable_strict_mode
from letta.llm_api.error_utils import is_context_window_overflow_message
from letta.llm_api.kept_thinking import carries_thinking
from letta.llm_api.llm_client import LLMClient
from letta.llm_api.tool_call_arguments import UNREADABLE_RESULT, read_tool_call_arguments
from letta.local_llm.constants import INNER_THOUGHTS_KWARG
from letta.log import describe_error, get_logger
from letta.observability import step_recorder_integration as _sri
from letta.orm.errors import NoResultFound
from letta.otel.tracing import _payload_capture_enabled, log_event, trace_method, tracer
from letta.prompts.prompt_generator import PromptGenerator
from letta.schemas.agent import AgentState, UpdateAgent
from letta.schemas.enums import AgentType, LLMCallType, MessageStreamStatus, RunStatus, StepStatus
from letta.schemas.letta_message import LettaMessage, MessageType
from letta.schemas.letta_message_content import OmittedReasoningContent, ReasoningContent, RedactedReasoningContent, TextContent
from letta.schemas.letta_request import ClientSkillSchema, ClientToolSchema
from letta.schemas.letta_response import LettaResponse
from letta.schemas.letta_stop_reason import LettaStopReason, StopReasonType
from letta.schemas.message import Message, MessageCreate, MessageUpdate
from letta.schemas.openai.chat_completion_response import (
    FunctionCall,
    ToolCall,
    UsageStatistics,
    UsageStatisticsCompletionTokenDetails,
    UsageStatisticsPromptTokenDetails,
)
from letta.schemas.provider_trace import BillingContext
from letta.schemas.step import Step, StepProgression
from letta.schemas.step_metrics import StepMetrics
from letta.schemas.tool import Tool
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.schemas.usage import LettaUsageStatistics
from letta.schemas.user import User
from letta.security import agent_security as _sec, audit_helpers as _ah, output_filter as _outf
from letta.security.agent_security import stop_reason_for_trip
from letta.security.arg_canonicalizer import canonicalize_tool_args
from letta.security.audit import Attribution
from letta.server.rest_api.utils import (
    create_approval_request_message_from_llm_response,
    create_letta_messages_from_llm_response,
)
from letta.services.agent_manager import AgentManager
from letta.services.archive_manager import ArchiveManager
from letta.services.block_manager import BlockManager
from letta.services.credit_verification_service import CreditVerificationService
from letta.services.error_words import the_sentence, where_it_happened
from letta.services.helpers.tool_parser_helper import runtime_override_tool_json_schema
from letta.services.message_manager import MessageManager
from letta.services.passage_manager import PassageManager
from letta.services.run_manager import RunManager
from letta.services.step_manager import StepManager
from letta.services.summarizer.enums import SummarizationMode
from letta.services.summarizer.summarizer import Summarizer
from letta.services.telemetry_manager import TelemetryManager
from letta.services.tool_executor.tool_execution_manager import ToolExecutionManager
from letta.settings import settings, summarizer_settings
from letta.system import package_function_response
from letta.types import JsonDict
from letta.utils import log_telemetry, safe_create_task, safe_create_task_with_return, united_diff, validate_function_response


def _approval_response_matches_request(approval_request: Message, approval_response: Message) -> bool:
    """v0.16.38: exact-call binding check for the single-call (legacy)
    approval flow.

    Extracted verbatim from _step's binding block so it can be unit-tested
    directly. Pure function — no self state. True only when the response
    names the exact tool call the request was issued for.

    Note: V2 is the single-call legacy path; V3's multi-call ID-set binding
    lives in letta_agent_v3._extract_approval_actions. The two are NOT copies
    and were deliberately not merged (v0.16.37 review).
    """
    requested_call_id = approval_request.tool_calls[0].id if approval_request.tool_calls else None
    return approval_response.tool_call_id == requested_call_id


class LettaAgentV2(BaseAgentV2):
    """
    Abstract base class for the Letta agent loop, handling message management,
    LLM API requests, tool execution, and context tracking.

    This implementation uses a unified execution path through the _step method,
    supporting both blocking and streaming LLM interactions via the adapter pattern.
    """

    def __init__(
        self,
        agent_state: AgentState,
        actor: User,
        attribution: Attribution = None,
    ):
        super().__init__(agent_state, actor, attribution=attribution)
        self.logger = get_logger(agent_state.id)
        self.tool_rules_solver = ToolRulesSolver(tool_rules=agent_state.tool_rules)
        self.llm_client = LLMClient.create(
            provider_type=agent_state.llm_config.model_endpoint_type,
            put_inner_thoughts_first=True,
            actor=actor,
        )
        self._initialize_state()

        # Manager classes
        self.agent_manager = AgentManager()
        self.archive_manager = ArchiveManager()
        self.block_manager = BlockManager()
        self.run_manager = RunManager()
        self.message_manager = MessageManager()
        self.passage_manager = PassageManager()
        self.step_manager = StepManager()
        self.telemetry_manager = TelemetryManager()
        self.credit_verification_service = CreditVerificationService()

        ## TODO: Expand to more
        # if summarizer_settings.enable_summarization and model_settings.openai_api_key:
        #    self.summarization_agent = EphemeralSummaryAgent(
        #        target_block_label="conversation_summary",
        #        agent_id=self.agent_state.id,
        #        block_manager=self.block_manager,
        #        message_manager=self.message_manager,
        #        agent_manager=self.agent_manager,
        #        actor=self.actor,
        #    )

        # Initialize summarizer for context window management
        self.summarizer = Summarizer(
            mode=(
                SummarizationMode.STATIC_MESSAGE_BUFFER
                if self.agent_state.agent_type == AgentType.voice_convo_agent
                else summarizer_settings.mode
            ),
            summarizer_agent=None,  # self.summarization_agent,
            message_buffer_limit=summarizer_settings.message_buffer_limit,
            message_buffer_min=summarizer_settings.message_buffer_min,
            partial_evict_summarizer_percentage=summarizer_settings.partial_evict_summarizer_percentage,
            agent_manager=self.agent_manager,
            message_manager=self.message_manager,
            actor=self.actor,
            agent_id=self.agent_state.id,
        )

    @trace_method
    async def build_request(
        self,
        input_messages: list[MessageCreate],
        client_skills: list[ClientSkillSchema] | None = None,
        client_tools: list[ClientToolSchema] | None = None,
        conversation_id: str | None = None,
        override_system: str | None = None,
    ) -> dict:
        """
        Build the request data for an LLM call without actually executing it.

        This is useful for debugging and testing to see what would be sent to the LLM.

        Args:
            input_messages: List of new messages to process
            client_skills: Optional client-side skills to include in system prompt
            client_tools: Optional client-side tools to include in tool list (V2 ignores, V3 uses)
            conversation_id: Optional conversation ID (V2 ignores, V3 uses for scoped context)

        Returns:
            dict: The request data that would be sent to the LLM
        """
        request = {}
        self.client_skills = client_skills or []
        self.override_system = override_system
        in_context_messages, input_messages_to_persist = await _prepare_in_context_messages_no_persist_async(
            input_messages, self.agent_state, self.message_manager, self.actor, None, attribution=self.attribution
        )
        response = self._step(
            run_id=None,
            messages=in_context_messages + input_messages_to_persist,
            llm_adapter=LettaLLMRequestAdapter(
                llm_client=self.llm_client,
                llm_config=self.agent_state.llm_config,
                call_type=LLMCallType.agent_step,
                agent_id=self.agent_state.id,
                agent_tags=self.agent_state.tags,
                org_id=self.actor.organization_id,
                user_id=self.actor.id,
            ),
            dry_run=True,
            enforce_run_id_set=False,
        )
        async for chunk in response:
            request = chunk  # First chunk contains request data
            break

        return request

    @trace_method
    async def step(
        self,
        input_messages: list[MessageCreate],
        max_steps: int = DEFAULT_MAX_STEPS,
        run_id: str | None = None,
        use_assistant_message: bool = True,
        include_return_message_types: list[MessageType] | None = None,
        request_start_timestamp_ns: int | None = None,
        client_tools: list[ClientToolSchema] | None = None,
        client_skills: list[ClientSkillSchema] | None = None,
        override_system: str | None = None,
        include_compaction_messages: bool = False,  # Not used in V2, but accepted for API compatibility
        billing_context: "BillingContext | None" = None,
    ) -> LettaResponse:
        """
        Execute the agent loop in blocking mode, returning all messages at once.

        Args:
            input_messages: List of new messages to process
            max_steps: Maximum number of agent steps to execute
            run_id: Optional job/run ID for tracking
            use_assistant_message: Whether to use assistant message format
            include_return_message_types: Filter for which message types to return
            request_start_timestamp_ns: Start time for tracking request duration
            client_tools: Optional list of client-side tools (not used in V2, for API compatibility)
            include_compaction_messages: Not used in V2, but accepted for API compatibility.

        Returns:
            LettaResponse: Complete response with all messages and metadata
        """
        self._initialize_state()
        self.conversation_id = None
        self.client_skills = client_skills or []
        self.override_system = override_system
        # Initialize token budget and reset circuit breaker for this run
        _hard.init_run_hardening(self)
        request_span = self._request_checkpoint_start(request_start_timestamp_ns=request_start_timestamp_ns)

        in_context_messages, input_messages_to_persist = await _prepare_in_context_messages_no_persist_async(
            input_messages, self.agent_state, self.message_manager, self.actor, run_id, attribution=self.attribution
        )
        in_context_messages = in_context_messages + input_messages_to_persist
        response_letta_messages = []
        credit_task = None
        max_steps = clamp_max_steps(max_steps)
        self.run_limits = await _sec.load_run_limits(self, run_id=run_id)
        self.token_budget = self.run_limits.budget
        for i in range(max_steps):
            _trip = _sec.check_run_limits(getattr(self, "run_limits", None))
            if _trip is not None:
                self.stop_reason = LettaStopReason(stop_reason=stop_reason_for_trip(_trip))
                self.should_continue = False
                self.logger.warning(f"Run limit exceeded: {_trip}")
                await _sec.audit_run_limit_trip(self, _trip)
                break
            remaining_turns = max_steps - i - 1

            # Await credit check from previous iteration before running next step
            if credit_task is not None:
                if not await credit_task:
                    self.should_continue = False
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.insufficient_credits)
                    break
                credit_task = None

            response = self._step(
                messages=in_context_messages + self.response_messages,
                input_messages_to_persist=input_messages_to_persist,
                llm_adapter=LettaLLMRequestAdapter(
                    llm_client=self.llm_client,
                    llm_config=self.agent_state.llm_config,
                    call_type=LLMCallType.agent_step,
                    agent_id=self.agent_state.id,
                    agent_tags=self.agent_state.tags,
                    run_id=run_id,
                    org_id=self.actor.organization_id,
                    user_id=self.actor.id,
                ),
                run_id=run_id,
                use_assistant_message=use_assistant_message,
                include_return_message_types=include_return_message_types,
                request_start_timestamp_ns=request_start_timestamp_ns,
                remaining_turns=remaining_turns,
            )

            async for chunk in response:
                response_letta_messages.append(chunk)

            if not self.should_continue:
                break

            # Step succeeded — reset circuit breaker counters
            _hard.record_circuit_breaker_success(self)

            # Fire credit check to run in parallel with loop overhead / next step setup
            credit_task = safe_create_task_with_return(self._check_credits())

            input_messages_to_persist = []

        # Rebuild context window after stepping
        if not self.agent_state.message_buffer_autoclear:
            _sri.mark_summarization_start(self)
            await self.summarize_conversation_history(
                in_context_messages=in_context_messages,
                new_letta_messages=self.response_messages,
                total_tokens=self.usage.total_tokens,
                force=False,
                run_id=run_id,
            )
            _sri.record_summarization_completed(self, trigger_reason="post_loop")

        if self.stop_reason is None:
            self.stop_reason = LettaStopReason(stop_reason=StopReasonType.end_turn.value)

        # Security: log message_sent when the agent responds to the user
        if self.stop_reason.stop_reason == StopReasonType.end_turn.value:
            await _ah.log_message_sent(self.audit_logger, self.agent_id, self.actor, None, run_id, attribution=self.attribution)

        result = LettaResponse(messages=response_letta_messages, stop_reason=self.stop_reason, usage=self.usage)
        # Security: output filter runs before return (before audit log reflects redacted content)
        result = await _outf.apply_output_filters(self, result)
        if run_id:
            if self.job_update_metadata is None:
                self.job_update_metadata = {}
            self.job_update_metadata["result"] = result.model_dump(mode="json")

        await self._request_checkpoint_finish(
            request_span=request_span, request_start_timestamp_ns=request_start_timestamp_ns, run_id=run_id
        )
        return result

    @trace_method
    async def stream(
        self,
        input_messages: list[MessageCreate],
        max_steps: int = DEFAULT_MAX_STEPS,
        stream_tokens: bool = False,
        run_id: str | None = None,
        use_assistant_message: bool = True,
        include_return_message_types: list[MessageType] | None = None,
        request_start_timestamp_ns: int | None = None,
        conversation_id: str | None = None,  # Not used in V2, but accepted for API compatibility
        client_tools: list[ClientToolSchema] | None = None,
        client_skills: list[ClientSkillSchema] | None = None,
        override_system: str | None = None,
        include_compaction_messages: bool = False,  # Not used in V2, but accepted for API compatibility
        billing_context: BillingContext | None = None,
        openai_responses_websocket: bool = False,  # Not used in V2, but accepted for API compatibility
    ) -> AsyncGenerator[str, None]:
        """
        Execute the agent loop in streaming mode, yielding chunks as they become available.
        If stream_tokens is True, individual tokens are streamed as they arrive from the LLM,
        providing the lowest latency experience, otherwise each complete step (reasoning +
        tool call + tool return) is yielded as it completes.

        Args:
            input_messages: List of new messages to process
            max_steps: Maximum number of agent steps to execute
            stream_tokens: Whether to stream back individual tokens. Not all llm
                providers offer native token streaming functionality; in these cases,
                this api streams back steps rather than individual tokens.
            run_id: Optional job/run ID for tracking
            use_assistant_message: Whether to use assistant message format
            include_return_message_types: Filter for which message types to return
            request_start_timestamp_ns: Start time for tracking request duration
            client_tools: Optional list of client-side tools (not used in V2, for API compatibility)
            include_compaction_messages: Not used in V2, but accepted for API compatibility.

        Yields:
            str: JSON-formatted SSE data chunks for each completed step
        """
        self._initialize_state()
        self.conversation_id = conversation_id
        self.client_skills = client_skills or []
        self.override_system = override_system
        # Initialize token budget and reset circuit breaker for this run
        _hard.init_run_hardening(self)
        request_span = self._request_checkpoint_start(request_start_timestamp_ns=request_start_timestamp_ns)
        first_chunk = True

        if stream_tokens:
            llm_adapter = LettaLLMStreamAdapter(
                llm_client=self.llm_client,
                llm_config=self.agent_state.llm_config,
                call_type=LLMCallType.agent_step,
                agent_id=self.agent_state.id,
                agent_tags=self.agent_state.tags,
                run_id=run_id,
                org_id=self.actor.organization_id,
                user_id=self.actor.id,
            )
        else:
            llm_adapter = LettaLLMRequestAdapter(
                llm_client=self.llm_client,
                llm_config=self.agent_state.llm_config,
                call_type=LLMCallType.agent_step,
                agent_id=self.agent_state.id,
                agent_tags=self.agent_state.tags,
                run_id=run_id,
                org_id=self.actor.organization_id,
                user_id=self.actor.id,
            )

        try:
            in_context_messages, input_messages_to_persist = await _prepare_in_context_messages_no_persist_async(
                input_messages, self.agent_state, self.message_manager, self.actor, run_id, attribution=self.attribution
            )
            in_context_messages = in_context_messages + input_messages_to_persist
            # Parse skill state and add dynamic required-tool rules
            from letta.agents.skill_state import parse_and_strip_skill_state
            parse_and_strip_skill_state(in_context_messages, self.tool_rules_solver)
            credit_task = None
            max_steps = clamp_max_steps(max_steps)
            self.run_limits = await _sec.load_run_limits(self, run_id=run_id)
            self.token_budget = self.run_limits.budget
            for i in range(max_steps):
                _trip = _sec.check_run_limits(getattr(self, "run_limits", None))
                if _trip is not None:
                    self.stop_reason = LettaStopReason(stop_reason=stop_reason_for_trip(_trip))
                    self.should_continue = False
                    self.logger.warning(f"Run limit exceeded: {_trip}")
                    await _sec.audit_run_limit_trip(self, _trip)
                    break
                # Await credit check from previous iteration before running next step
                if credit_task is not None:
                    if not await credit_task:
                        self.should_continue = False
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.insufficient_credits)
                        break
                    credit_task = None

                response = self._step(
                    messages=in_context_messages + self.response_messages,
                    input_messages_to_persist=input_messages_to_persist,
                    llm_adapter=llm_adapter,
                    run_id=run_id,
                    use_assistant_message=use_assistant_message,
                    include_return_message_types=include_return_message_types,
                    request_start_timestamp_ns=request_start_timestamp_ns,
                )
                async for chunk in response:
                    if first_chunk:
                        request_span = self._request_checkpoint_ttft(request_span, request_start_timestamp_ns)
                    yield f"data: {chunk.model_dump_json()}\n\n"
                    first_chunk = False

                if not self.should_continue:
                    break

                # Fire credit check to run in parallel with loop overhead / next step setup
                credit_task = safe_create_task_with_return(self._check_credits())

                input_messages_to_persist = []

            if self.stop_reason is None:
                # terminated due to hitting max_steps
                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.max_steps.value)

            if not self.agent_state.message_buffer_autoclear:
                _sri.mark_summarization_start(self)
                await self.summarize_conversation_history(
                    in_context_messages=in_context_messages,
                    new_letta_messages=self.response_messages,
                    total_tokens=self.usage.total_tokens,
                    force=False,
                    run_id=run_id,
                )
                _sri.record_summarization_completed(self, trigger_reason="post_loop")

        except:
            if self.stop_reason and not first_chunk:
                yield f"data: {self.stop_reason.model_dump_json()}\n\n"
            raise

        if run_id:
            letta_messages = Message.to_letta_messages_from_list(
                self.response_messages,
                use_assistant_message=use_assistant_message,
                reverse=False,
            )
            if not self.stop_reason:
                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.end_turn.value)
            result = LettaResponse(messages=letta_messages, stop_reason=self.stop_reason, usage=self.usage)
            if self.job_update_metadata is None:
                self.job_update_metadata = {}
            self.job_update_metadata["result"] = result.model_dump(mode="json")

        # Security: log message_sent when the agent responds to the user
        # Fire unconditionally — not gated on run_id (audit_logger handles run_id=None)
        if self.stop_reason and self.stop_reason.stop_reason == StopReasonType.end_turn.value:
            await _ah.log_message_sent(self.audit_logger, self.agent_id, self.actor, None, run_id, attribution=self.attribution)

        await self._request_checkpoint_finish(
            request_span=request_span, request_start_timestamp_ns=request_start_timestamp_ns, run_id=run_id
        )
        for finish_chunk in self.get_finish_chunks_for_stream(self.usage, self.stop_reason):
            yield f"data: {finish_chunk}\n\n"

    @trace_method
    async def _step(
        self,
        messages: list[Message],
        llm_adapter: LettaLLMAdapter,
        run_id: Optional[str],
        input_messages_to_persist: list[Message] | None = None,
        use_assistant_message: bool = True,
        include_return_message_types: list[MessageType] | None = None,
        request_start_timestamp_ns: int | None = None,
        remaining_turns: int = -1,
        dry_run: bool = False,
        enforce_run_id_set: bool = True,
    ) -> AsyncGenerator[LettaMessage | dict, None]:
        """
        Execute a single agent step (one LLM call and tool execution).

        This is the core execution method that all public methods (step, stream_steps,
        stream_tokens) funnel through. It handles the complete flow of making an LLM
        request, processing the response, executing tools, and persisting messages.

        Args:
            messages: Current in-context messages
            llm_adapter: Adapter for LLM interaction (blocking or streaming)
            input_messages_to_persist: New messages to persist after execution
            run_id: Optional job/run ID for tracking
            use_assistant_message: Whether to use assistant message format
            include_return_message_types: Filter for which message types to yield
            request_start_timestamp_ns: Start time for tracking request duration
            remaining_turns: Number of turns remaining (for max_steps enforcement)
            dry_run: If true, only build and return the request without executing

        Yields:
            LettaMessage or dict: Chunks for streaming mode, or request data for dry_run
        Holdback note (v0.16.44, the canary completion): unlike the v3
        loop, this generator has NO streaming holdback — the LLM's
        tool_call chunks are yielded as they arrive, before the step's
        canary check runs, so a canary-bearing call can be visible in the
        raw stream even though execution is blocked and storage carries
        the marker. The v3 loop redacts before yield; bringing the same
        holdback to v2 is future work, stated here rather than claimed.
        """
        if enforce_run_id_set and run_id is None:
            raise AssertionError("run_id is required when enforce_run_id_set is True")

        step_progression = StepProgression.START
        caught_exception = None
        # TODO(@caren): clean this up
        # (v0.16.44, the canary completion): ids whose arguments carried a
        # canary — their stored function_arguments are the marker.
        self._security_blocked_tool_call_ids = set()
        tool_call, reasoning_content, agent_step_span, first_chunk, step_id, logged_step, _step_start_ns, step_metrics = (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        try:
            self.last_function_response = _load_last_function_response(messages)
            # Security: load policy and canary before any tool execution
            await _sec.load_tool_call_policy(self)
            await _sec.load_content_validation(self)
            await _sec.load_canary(self)
            valid_tools = await self._get_valid_tools()
            # Set valid_tool_names for prompt-based tool calling fallback
            self.agent_state.llm_config.valid_tool_names = {t["name"] for t in valid_tools}
            approval_request, approval_response = _maybe_get_approval_messages(messages)
            if approval_request and approval_response:
                # v0.16.37: exact-call binding. The
                # approval releases ONLY the tool call it was issued for —
                # a response whose tool_call_id doesn't match the request is
                # not an approval at all (treated as no approval; the call
                # is checked from scratch).
                # v0.16.38: the pure ID check lives in
                # _approval_response_matches_request so it can be unit-tested
                # directly; the logging (self state) stays here.
                if not _approval_response_matches_request(approval_request, approval_response):
                    requested_call_id = approval_request.tool_calls[0].id if approval_request.tool_calls else None
                    self.logger.warning(
                        f"Approval response tool_call_id {approval_response.tool_call_id!r} does not match "
                        f"approval request tool_call_id {requested_call_id!r} — ignoring approval"
                    )
                    approval_response = None
            if approval_request and approval_response:
                tool_call = approval_request.tool_calls[0]
                reasoning_content = approval_request.content
                step_id = approval_request.step_id
                step_metrics = await self.step_manager.get_step_metrics_async(step_id=step_id, actor=self.actor)
            else:
                # Check for job cancellation at the start of each step
                if run_id and await self._check_run_cancellation(run_id):
                    self.should_continue = False
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
                    self.logger.info(f"Agent execution cancelled for run {run_id}")
                    return

                step_id = generate_step_id()
                step_progression, logged_step, step_metrics, agent_step_span = await self._step_checkpoint_start(
                    step_id=step_id, run_id=run_id
                )

                messages = await self._refresh_messages(messages)
                force_tool_call = valid_tools[0]["name"] if len(valid_tools) == 1 else None
                for llm_request_attempt in range(summarizer_settings.max_summarizer_retries + 1):
                    try:
                        request_system_prompt = self.generate_request_system_prompt(
                            client_skills=self.client_skills,
                            current_system_message=messages[0],
                        )
                        request_data = await self.llm_client.prepare_request_data(
                            agent_type=self.agent_state.agent_type,
                            messages=messages,
                            llm_config=self.agent_state.llm_config,
                            tools=valid_tools,
                            force_tool_call=force_tool_call,
                            system=request_system_prompt,
                            without_thinking=self._the_thinking_is_too_long,
                        )
                        if dry_run:
                            yield request_data
                            return

                        # OTel: context composed after request data built
                        _sri.record_context_composed(self, messages=messages, valid_tools=valid_tools)

                        step_progression, step_metrics = self._step_checkpoint_llm_request_start(step_metrics, agent_step_span)

                        invocation = llm_adapter.invoke_llm(
                            request_data=request_data,
                            messages=messages,
                            tools=valid_tools,
                            use_assistant_message=use_assistant_message,
                            requires_approval_tools=self.tool_rules_solver.get_requires_approval_tools(
                                set([t["name"] for t in valid_tools])
                            ),
                            step_id=step_id,
                            actor=self.actor,
                        )
                        async for chunk in invocation:
                            if llm_adapter.supports_token_streaming():
                                if include_return_message_types is None or chunk.message_type in include_return_message_types:
                                    first_chunk = True
                                    yield chunk
                        # If you've reached this point without an error, break out of retry loop
                        break
                    except ValueError as e:
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.invalid_llm_response.value)
                        raise e
                    except LLMError as e:
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.llm_api_error.value)
                        # Circuit breaker: track consecutive LLM errors
                        action = _hard.record_circuit_breaker_error(self, "llm_api_error")
                        if action == "auto_compact":
                            self.logger.warning(
                                "Circuit breaker triggered for llm_api_error (%d consecutive), force-clearing context",
                                _hard.get_circuit_breaker_counts(self).get("llm_api_error", 0),
                            )
                            messages = await self.summarize_conversation_history(
                                in_context_messages=messages,
                                new_letta_messages=self.response_messages,
                                force=True,
                                run_id=run_id,
                                step_id=step_id,
                            )
                            continue  # retry with compacted context
                        raise e
                    except Exception as e:
                        # the thinking goes before a summary is made. An answer that isn't streamed brings the client's own error
                        is_the_last_try = llm_request_attempt == summarizer_settings.max_summarizer_retries
                        if carries_thinking(request_data) and is_context_window_overflow_message(str(e)) and not is_the_last_try:
                            self._the_thinking_is_too_long = True
                            continue
                        if isinstance(e, ContextWindowExceededError) and llm_request_attempt < summarizer_settings.max_summarizer_retries:
                            # Circuit breaker: track consecutive context overflow errors
                            action = _hard.record_circuit_breaker_error(self, "context_window_overflow")
                            if action == "auto_compact":
                                self.logger.warning(
                                    "Circuit breaker triggered for context_window_overflow (%d consecutive), force-clearing context",
                                    _hard.get_circuit_breaker_counts(self).get("context_window_overflow", 0),
                                )
                            # Retry case
                            messages = await self.summarize_conversation_history(
                                in_context_messages=messages,
                                new_letta_messages=self.response_messages,
                                force=True,
                                run_id=run_id,
                                step_id=step_id,
                            )
                        elif is_context_window_overflow_message(str(e)) and not isinstance(e, ContextWindowExceededError):
                            raise self.llm_client.handle_llm_error(e, llm_config=self.agent_state.llm_config)
                        else:
                            raise e

                step_progression, step_metrics = self._step_checkpoint_llm_request_finish(
                    step_metrics, agent_step_span, llm_adapter.llm_request_finish_timestamp_ns
                )

                await self._update_global_usage_stats(llm_adapter.usage)

                # OTel: LLM response processed (after usage stats updated for per-step tokens)
                _sri.record_llm_response(self, reasoning_content=reasoning_content or llm_adapter.reasoning_content, model_name=self.agent_state.llm_config.model)

                # stopped while the model was writing: run no tool, store nothing
                if run_id and await self._check_run_cancellation(run_id):
                    self.should_continue = False
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
                    return

            # Handle the AI response with the extracted data
            if tool_call is None and llm_adapter.tool_call is None:
                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.no_tool_call.value)
                raise in_our_own_words(LLMError("No tool calls found in response, model must make a tool call"))

            # TODO: how should be associate input messages with runs?
            ## Set run_id on input messages before persisting
            # if input_messages_to_persist and run_id:
            #    for message in input_messages_to_persist:
            #        if message.run_id is None:
            #            message.run_id = run_id

            persisted_messages, self.should_continue, self.stop_reason = await self._handle_ai_response(
                tool_call or llm_adapter.tool_call,
                [tool["name"] for tool in valid_tools],
                self.agent_state,
                self.tool_rules_solver,
                UsageStatistics(
                    completion_tokens=self.usage.completion_tokens,
                    prompt_tokens=self.usage.prompt_tokens,
                    total_tokens=self.usage.total_tokens,
                ),
                reasoning_content=reasoning_content or llm_adapter.reasoning_content,
                pre_computed_assistant_message_id=llm_adapter.message_id,
                step_id=step_id,
                initial_messages=input_messages_to_persist,
                agent_step_span=agent_step_span,
                is_final_step=(remaining_turns == 0),
                run_id=run_id,
                step_metrics=step_metrics,
                the_cut=why_this_answer_was_cut_off(llm_adapter) if approval_response is None else None,
                is_approval=approval_response.approve if approval_response is not None else False,
                is_denial=(approval_response.approve == False) if approval_response is not None else False,
                denial_reason=approval_response.denial_reason if approval_response is not None else None,
            )
            enforce_budget_override(self)

            new_message_idx = len(input_messages_to_persist) if input_messages_to_persist else 0
            self.response_messages.extend(persisted_messages[new_message_idx:])

            if len(persisted_messages) == new_message_idx:
                pass  # the call was refused: there is nothing to show
            elif llm_adapter.supports_token_streaming():
                if persisted_messages[-1].role != "approval":
                    tool_return = [msg for msg in persisted_messages if msg.role == "tool"][-1].to_letta_messages()[0]
                    if not (use_assistant_message and tool_return.name == "send_message"):
                        if include_return_message_types is None or tool_return.message_type in include_return_message_types:
                            yield tool_return
            else:
                filter_user_messages = [m for m in persisted_messages[new_message_idx:] if m.role != "user"]
                letta_messages = Message.to_letta_messages_from_list(
                    filter_user_messages,
                    use_assistant_message=use_assistant_message,
                    reverse=False,
                )
                for message in letta_messages:
                    if include_return_message_types is None or message.message_type in include_return_message_types:
                        yield message

            # Persist approval responses immediately to prevent agent from getting into a bad state
            if (
                len(persisted_messages) > 1
                and len(input_messages_to_persist) == 1
                and input_messages_to_persist[0].role == "approval"
                and persisted_messages[0].role == "approval"
                and persisted_messages[1].role == "tool"
            ):
                self._needs_its_lock()
                self.agent_state.message_ids = self.agent_state.message_ids + [m.id for m in persisted_messages[:2]]
                await self.agent_manager.update_message_ids_async(
                    agent_id=self.agent_state.id, message_ids=self.agent_state.message_ids, actor=self.actor
                )
            step_progression, step_metrics = await self._step_checkpoint_finish(step_metrics, agent_step_span, logged_step)
        except LLMRequestStoppedError:
            if run_id:
                await self._check_run_cancellation(run_id)  # writes the event if the app was revoked
            self.should_continue = False
            self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
            return
        except Exception as e:
            caught_exception = e
            self.logger.warning(f"Error during step processing: {describe_error(e)}")
            self.job_update_metadata = {"error": the_sentence(e)}

            if the_limit := await _sec.the_runs_limit_behind(self, e):
                self.stop_reason = LettaStopReason(stop_reason=the_limit)

            # This indicates we failed after we decided to stop stepping, which indicates a bug with our flow.
            if not self.stop_reason:
                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.error.value)
            elif self.stop_reason.stop_reason in (StopReasonType.end_turn, StopReasonType.max_steps, StopReasonType.tool_rule):
                self.logger.error("Error occurred during step processing, with valid stop reason: %s", self.stop_reason.stop_reason)
            elif self.stop_reason.stop_reason not in (
                StopReasonType.no_tool_call,
                StopReasonType.invalid_tool_call,
                StopReasonType.invalid_llm_response,
                StopReasonType.llm_api_error,
            ):
                self.logger.error("Error occurred during step processing, with unexpected stop reason: %s", self.stop_reason.stop_reason)
            raise e
        finally:
            self.logger.debug("Running cleanup for agent loop run: %s", run_id)
            self.logger.info("Running final update. Step Progression: %s", step_progression)
            try:
                if step_progression == StepProgression.FINISHED:
                    if not self.should_continue:
                        if self.stop_reason is None:
                            self.stop_reason = LettaStopReason(stop_reason=StopReasonType.end_turn.value)
                        if logged_step and step_id:
                            await self.step_manager.update_step_stop_reason(self.actor, step_id, self.stop_reason.stop_reason)
                    return
                if step_progression < StepProgression.STEP_LOGGED:
                    # Error occurred before step was fully logged

                    if logged_step and caught_exception is None and await self._run_is_cancelled(run_id):
                        # stopped: nobody reads on, or the request to the model was ended
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
                        await self.step_manager.update_step_cancelled_async(self.actor, step_id, self.stop_reason)
                    elif logged_step:
                        await self.step_manager.update_step_error_async(
                            actor=self.actor,
                            step_id=step_id,  # Use original step_id for telemetry
                            error_type=type(caught_exception).__name__ if caught_exception is not None else "Unknown",
                            error_message=the_sentence(caught_exception) if caught_exception is not None else "Unknown error",
                            error_traceback=where_it_happened(caught_exception),
                            stop_reason=self.stop_reason,
                        )
                if step_progression <= StepProgression.STREAM_RECEIVED:
                    if first_chunk and settings.track_errored_messages and input_messages_to_persist:
                        for message in input_messages_to_persist:
                            message.is_err = True
                            message.step_id = step_id
                            message.run_id = run_id
                        await self.message_manager.create_many_messages_async(
                            input_messages_to_persist,
                            actor=self.actor,
                            project_id=self.agent_state.project_id,
                            template_id=self.agent_state.template_id,
                        )
                elif step_progression <= StepProgression.LOGGED_TRACE:
                    if self.stop_reason is None:
                        self.logger.error("Error in step after logging step")
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.error.value)
                    if logged_step:
                        await self.step_manager.update_step_stop_reason(self.actor, step_id, self.stop_reason.stop_reason)
                else:
                    self.logger.error("Invalid StepProgression value")

                # Do tracking for failure cases. Can consolidate with success conditions later.
                if settings.track_stop_reason:
                    await self._log_request(request_start_timestamp_ns, None, self.job_update_metadata, is_error=True, run_id=run_id)

                # Record partial step metrics on failure (capture whatever timing data we have)
                if logged_step and step_metrics and step_progression < StepProgression.FINISHED:
                    # Calculate total step time up to the failure point
                    step_metrics.step_ns = get_utc_timestamp_ns() - step_metrics.step_start_ns

                    await self._record_step_metrics(
                        step_id=step_id,
                        step_metrics=step_metrics,
                        run_id=run_id,
                    )
            except NoResultFound:
                # Expected shape after an abandoned run — one clean line, no traceback.
                self.logger.info(
                    f"Skipping post-completion step tracking: step/run rows absent (abandoned run?) run_id={run_id}"
                )
            except Exception as e:
                # Normalized from ERROR to WARNING: an expected-condition handler
                # logging at error level is part of the noise problem.
                self.logger.warning(f"Error during post-completion step tracking: {describe_error(e)}")

    def _initialize_state(self):
        self._initialize_security()
        self.should_continue = True
        self.stop_reason = None
        self.usage = LettaUsageStatistics()
        self._the_thinking_is_too_long = False  # the model server refused a prompt with it
        self.last_step_usage: LettaUsageStatistics | None = None  # Per-step usage for Step token details
        self.job_update_metadata = None
        self.last_function_response = None
        self.response_messages = []
        # v0.16.27 prompt-mode empty-step handling (V3, but initialized here
        # in shared _initialize_state next to response_messages so any
        # instance-reusing path (WS adapter, batch, future eval runners)
        # cannot leak a set nudge flag or a stale notice marker across turns):
        self._empty_step_nudged = False
        # calls that couldn't be read: how many answers of this turn had one, and
        # what the model is told about the last one in the next request only
        self._unreadable_answers = 0
        self._the_unreadable_pair = None
        self._pending_notice_text = None
        self._pending_notice_step_id = None
        # v0.16.32 security-flag propagation: the single accumulated
        # source; SSE event, assistant-message metadata, and run-metadata
        # summary all DERIVE from this list (single-source discipline).
        self._security_flags: list = []
        self.override_system: str | None = None
        self._budget_exceeded: bool = False

    async def _check_credits(self) -> bool:
        """Check if the organization still has credits. Returns True if OK or not configured."""
        try:
            await self.credit_verification_service.verify_credits(self.actor.organization_id, self.agent_state.id)
            return True
        except InsufficientCreditsError:
            self.logger.warning(
                f"Insufficient credits for organization {self.actor.organization_id}, agent {self.agent_state.id}, stopping agent loop"
            )
            return False

    @trace_method
    async def _check_run_cancellation(self, run_id) -> bool:
        if getattr(self, "has_lost_its_lock", False):
            # it isn't stopped: it fails, like for any other error
            raise ConversationLockLostError()
        if getattr(self, "_stopped_run_id", None) == run_id:
            return True  # once is enough: one event for one run
        try:
            run = await self.run_manager.get_run_by_id(run_id=run_id, actor=self.actor)
            if run.status != RunStatus.cancelled:
                from letta.security.principal_resume import principal_allowed, record_refused_principal

                # the app was revoked or detached while its run was going
                if await principal_allowed(run.principal_id, self.actor.organization_id):
                    return False
                await record_refused_principal(principal_id=run.principal_id, organization_id=self.actor.organization_id, run_id=run_id)
            self._stopped_run_id = run_id
            return True
        except NoResultFound:
            # the run was deleted while it was going
            self._stopped_run_id = run_id
            return True
        except Exception as e:
            # Log the error but don't fail the execution
            self.logger.warning(f"Failed to check job cancellation status for job {run_id}: {describe_error(e)}")
            return False

    def _needs_its_lock(self) -> None:
        """Before anything is stored: with another turn in the conversation, this one's list of messages is an old one.

        A caller that doesn't read its answer can hold a turn for a long time between two pieces.
        """
        if getattr(self, "has_lost_its_lock", False):
            raise ConversationLockLostError()

    async def _run_is_cancelled(self, run_id) -> bool:
        try:
            return bool(run_id) and (getattr(self, "_stopped_run_id", None) == run_id or (await self.run_manager.get_run_by_id(run_id=run_id, actor=self.actor)).status == RunStatus.cancelled)
        except Exception:
            return False

    @trace_method
    async def _refresh_messages(self, in_context_messages: list[Message], force_system_prompt_refresh: bool = False):
        """Refresh in-context messages.

        This performs two tasks:
        1) Rebuild the *system prompt* only if the memory/tool-rules/directories section has changed.
           This avoids rebuilding the system prompt on every step due to dynamic metadata (e.g. message counts),
           which can bust prefix caching.
        2) Scrub inner thoughts from messages.

        Args:
            in_context_messages: Current in-context messages
            force_system_prompt_refresh: If True, forces evaluation of whether the system prompt needs to be rebuilt.
                (The rebuild will still be skipped if memory/tool-rules/directories haven't changed.)

        Returns:
            Refreshed in-context messages.
        """
        # Only rebuild when explicitly forced (e.g., after compaction).
        # Normal turns should not trigger system prompt recompilation.
        if force_system_prompt_refresh:
            try:
                in_context_messages = await self._rebuild_memory(
                    in_context_messages,
                    num_messages=None,
                    num_archival_memories=None,
                    force=True,
                )
            except Exception:
                raise

        # Always scrub inner thoughts regardless of system prompt refresh
        in_context_messages = scrub_inner_thoughts_from_messages(in_context_messages, self.agent_state.llm_config)
        return in_context_messages

    @trace_method
    def generate_request_system_prompt(
        self,
        client_skills: list[ClientSkillSchema] | None,
        current_system_message: Message,
    ) -> str:
        """Build request-scoped system prompt text without persisting request skills."""
        if self.override_system is not None:
            # Request-scoped system overrides must pass through exactly as provided.
            # Do not append compiled skills in this mode.
            return self.override_system

        current_system_text = current_system_message.content[0].text
        request_skills_block = self.agent_state.memory.compile_available_skills(client_skills=client_skills)
        if not request_skills_block:
            return current_system_text
        return current_system_text.rstrip("\n") + "\n\n" + request_skills_block.lstrip("\n")

    @trace_method
    async def _rebuild_memory(
        self,
        in_context_messages: list[Message],
        num_messages: int | None,
        num_archival_memories: int | None,
        force: bool = False,
    ):
        agent_state = await self.agent_manager.refresh_memory_async(agent_state=self.agent_state, actor=self.actor)

        tool_constraint_block = None
        if self.tool_rules_solver is not None:
            tool_constraint_block = self.tool_rules_solver.compile_tool_rule_prompts()

        archive = await self.archive_manager.get_default_archive_for_agent_async(
            agent_id=self.agent_state.id,
            actor=self.actor,
        )

        if archive:
            archive_tags = await self.passage_manager.get_unique_tags_for_archive_async(
                archive_id=archive.id,
                actor=self.actor,
            )
        else:
            archive_tags = None

        curr_system_message = in_context_messages[0]
        curr_system_message_text = curr_system_message.content[0].text

        # refresh files
        agent_state = await self.agent_manager.refresh_file_blocks(agent_state=agent_state, actor=self.actor)

        # generate memory string with current state
        curr_memory_str = agent_state.memory.compile(
            tool_usage_rules=tool_constraint_block,
            sources=agent_state.sources,
            max_files_open=agent_state.max_files_open,
            llm_config=agent_state.llm_config,
        )

        # Skip rebuild unless explicitly forced and unless system/memory content actually changed.
        system_prompt_changed = agent_state.system not in curr_system_message_text
        memory_changed = curr_memory_str not in curr_system_message_text
        if (not force) and (not system_prompt_changed) and (not memory_changed):
            self.logger.debug(
                f"Memory, sources, and system prompt haven't changed for agent id={agent_state.id} and actor=({self.actor.id}, {self.actor.name}), skipping system prompt rebuild"
            )
            return in_context_messages

        memory_edit_timestamp = get_utc_time()

        # size of messages and archival memories
        if num_messages is None:
            num_messages = await self.message_manager.size_async(actor=self.actor, agent_id=agent_state.id)
        if num_archival_memories is None:
            num_archival_memories = await self.passage_manager.agent_passage_size_async(actor=self.actor, agent_id=agent_state.id)

        new_system_message_str = PromptGenerator.get_system_message_from_compiled_memory(
            system_prompt=agent_state.system,
            memory_with_sources=curr_memory_str,
            agent_id=agent_state.id,
            conversation_id=self.conversation_id or "default",
            in_context_memory_last_edit=memory_edit_timestamp,
            timezone=agent_state.timezone,
            previous_message_count=num_messages - len(in_context_messages),
            archival_memory_size=num_archival_memories,
            archive_tags=archive_tags,
        )

        diff = united_diff(curr_system_message_text, new_system_message_str)
        if len(diff) > 0:
            self.logger.debug("Rebuilding the system message with new memory")

            # [DB Call] Update Messages
            new_system_message = await self.message_manager.update_message_by_id_async(
                curr_system_message.id, message_update=MessageUpdate(content=new_system_message_str), actor=self.actor
            )
            # OTel: memory rebuilt with actual change flags
            _sri.record_memory_rebuilt_explicit(self, block_count=len(agent_state.memory.blocks) if agent_state.memory.blocks else 0, system_prompt_changed=system_prompt_changed, memory_changed=memory_changed)
            return [new_system_message, *in_context_messages[1:]]

        else:
            return in_context_messages

    @trace_method
    async def _get_valid_tools(self):
        tools = self.agent_state.tools
        valid_tool_names = self.tool_rules_solver.get_allowed_tool_names(
            available_tools=set([t.name for t in tools]),
            last_function_response=self.last_function_response,
            error_on_empty=False,  # Return empty list instead of raising error
        ) or list(set(t.name for t in tools))
        # agent-to-agent messaging is disabled: the multi-agent tools
        # are never offered to the model
        from letta.security.agent_to_agent_gate import is_multi_agent_tool_name

        allowed_tools = [
            enable_strict_mode(t.json_schema, strict=self.agent_state.llm_config.strict)
            for t in tools
            if t.name in set(valid_tool_names) and not is_multi_agent_tool_name(t.name)
        ]

        # Apply small-model constraints: simplify schemas and limit tool count
        # BEFORE runtime_override_tool_json_schema so heartbeat descriptions stay intact
        constraints = self.agent_state.llm_config.constraints
        if constraints:
            if constraints.simplify_tool_schemas:
                from letta.llm_api.schema_simplifier import simplify_tool_schemas
                allowed_tools = simplify_tool_schemas(allowed_tools)

            if constraints.max_tools and len(allowed_tools) > constraints.max_tools:
                essential_names = {"send_message"}
                essential = [t for t in allowed_tools if t.get("name") in essential_names]
                non_essential = [t for t in allowed_tools if t.get("name") not in essential_names]
                remaining = constraints.max_tools - len(essential)
                if remaining > 0:
                    allowed_tools = essential + non_essential[:remaining]
                else:
                    allowed_tools = essential
                self.logger.info(
                    f"max_tools={constraints.max_tools}: kept {len(allowed_tools)} of "
                    f"{len(essential) + len(non_essential)} tools"
                )

        terminal_tool_names = {rule.tool_name for rule in self.tool_rules_solver.terminal_tool_rules}
        allowed_tools = runtime_override_tool_json_schema(
            tool_list=allowed_tools,
            response_format=self.agent_state.response_format,
            request_heartbeat=True,
            terminal_tools=terminal_tool_names,
        )
        return allowed_tools

    @trace_method
    def _request_checkpoint_start(self, request_start_timestamp_ns: int | None) -> Span | None:
        if request_start_timestamp_ns is not None:
            request_span = tracer.start_span("time_to_first_token", start_time=request_start_timestamp_ns)
            request_span.set_attributes(
                {f"llm_config.{k}": v for k, v in self.agent_state.llm_config.model_dump().items() if v is not None}
            )
            return request_span
        return None

    @trace_method
    def _request_checkpoint_ttft(self, request_span: Span | None, request_start_timestamp_ns: int | None) -> Span | None:
        if request_span:
            ttft_ns = get_utc_timestamp_ns() - request_start_timestamp_ns
            request_span.add_event(name="time_to_first_token_ms", attributes={"ttft_ms": ns_to_ms(ttft_ns)})
            return request_span
        return None

    @trace_method
    async def _request_checkpoint_finish(
        self, request_span: Span | None, request_start_timestamp_ns: int | None, run_id: str | None
    ) -> None:
        await self._log_request(request_start_timestamp_ns, request_span, self.job_update_metadata, is_error=False, run_id=run_id)
        return None

    @trace_method
    async def _step_checkpoint_start(self, step_id: str, run_id: str | None) -> Tuple[StepProgression, Step, StepMetrics, Span]:
        step_start_ns = get_utc_timestamp_ns()
        step_metrics = StepMetrics(id=step_id, step_start_ns=step_start_ns)
        agent_step_span = tracer.start_span("agent_step", start_time=step_start_ns)
        agent_step_span.set_attributes({"step_id": step_id})
        # Create step early with PENDING status
        logged_step = await self.step_manager.log_step_async(
            actor=self.actor,
            agent_id=self.agent_state.id,
            provider_name=self.agent_state.llm_config.model_endpoint_type,
            provider_category=self.agent_state.llm_config.provider_category or "base",
            model=self.agent_state.llm_config.model,
            model_endpoint=self.agent_state.llm_config.model_endpoint,
            context_window_limit=self.agent_state.llm_config.context_window,
            usage=UsageStatistics(completion_tokens=0, prompt_tokens=0, total_tokens=0),
            provider_id=None,
            run_id=run_id,
            step_id=step_id,
            project_id=self.agent_state.project_id,
            status=StepStatus.PENDING,
            model_handle=self.agent_state.llm_config.handle,
        )

        # Also create step metrics early and update at the end of the step
        self._record_step_metrics(step_id=step_id, step_metrics=step_metrics, run_id=run_id)
        return StepProgression.START, logged_step, step_metrics, agent_step_span

    @trace_method
    def _step_checkpoint_llm_request_start(self, step_metrics: StepMetrics, agent_step_span: Span) -> Tuple[StepProgression, StepMetrics]:
        llm_request_start_ns = get_utc_timestamp_ns()
        step_metrics.llm_request_start_ns = llm_request_start_ns
        agent_step_span.add_event(
            name="request_start_to_provider_request_start_ns",
            attributes={"request_start_to_provider_request_start_ns": ns_to_ms(llm_request_start_ns)},
        )
        return StepProgression.START, step_metrics

    @trace_method
    def _step_checkpoint_llm_request_finish(
        self, step_metrics: StepMetrics, agent_step_span: Span, llm_request_finish_timestamp_ns: int
    ) -> Tuple[StepProgression, StepMetrics]:
        llm_request_ns = llm_request_finish_timestamp_ns - step_metrics.llm_request_start_ns
        step_metrics.llm_request_ns = llm_request_ns
        agent_step_span.add_event(name="llm_request_ms", attributes={"duration_ms": ns_to_ms(llm_request_ns)})
        return StepProgression.RESPONSE_RECEIVED, step_metrics

    @trace_method
    async def _step_checkpoint_finish(
        self, step_metrics: StepMetrics, agent_step_span: Span | None, logged_step: Step | None
    ) -> Tuple[StepProgression, StepMetrics]:
        if step_metrics.step_start_ns:
            step_ns = get_utc_timestamp_ns() - step_metrics.step_start_ns
            step_metrics.step_ns = step_ns
            if agent_step_span is not None:
                agent_step_span.add_event(name="step_ms", attributes={"duration_ms": ns_to_ms(step_ns)})
                agent_step_span.end()
            self._record_step_metrics(step_id=step_metrics.id, step_metrics=step_metrics)

        # Update step with actual usage now that we have it (if step was created)
        if logged_step:
            # Use per-step usage for Step token details (not accumulated self.usage)
            # Each Step should store its own per-step values, not accumulated totals
            step_usage = self.last_step_usage if self.last_step_usage else self.usage

            # Build detailed token breakdowns from per-step LettaUsageStatistics
            # Use `is not None` to capture 0 values (meaning "provider reported 0 cached/reasoning tokens")
            # Only include fields that were actually reported by the provider
            prompt_details = None
            if step_usage.cached_input_tokens is not None or step_usage.cache_write_tokens is not None:
                prompt_details = UsageStatisticsPromptTokenDetails(
                    cached_tokens=step_usage.cached_input_tokens if step_usage.cached_input_tokens is not None else None,
                    cache_read_tokens=step_usage.cached_input_tokens if step_usage.cached_input_tokens is not None else None,
                    cache_creation_tokens=step_usage.cache_write_tokens if step_usage.cache_write_tokens is not None else None,
                )

            completion_details = None
            if step_usage.reasoning_tokens is not None:
                completion_details = UsageStatisticsCompletionTokenDetails(
                    reasoning_tokens=step_usage.reasoning_tokens,
                )

            await self.step_manager.update_step_success_async(
                self.actor,
                step_metrics.id,
                UsageStatistics(
                    completion_tokens=step_usage.completion_tokens,
                    prompt_tokens=step_usage.prompt_tokens,
                    total_tokens=step_usage.total_tokens,
                    prompt_tokens_details=prompt_details,
                    completion_tokens_details=completion_details,
                ),
                self.stop_reason,
            )
        return StepProgression.FINISHED, step_metrics

    async def _update_global_usage_stats(self, step_usage_stats: LettaUsageStatistics):
        # Save per-step usage for Step token details (before accumulating)
        self.last_step_usage = step_usage_stats

        # For newer agent loops (e.g. V3), we also maintain a running
        # estimate of the current context size derived from the latest
        # step's total tokens. This can then be safely adjusted after
        # summarization without mutating the historical per-step usage
        # stored in Step metrics.
        if hasattr(self, "context_token_estimate"):
            self.context_token_estimate = step_usage_stats.total_tokens

        # Accumulate into global usage
        self.usage.step_count += step_usage_stats.step_count
        self.usage.completion_tokens += step_usage_stats.completion_tokens
        self.usage.prompt_tokens += step_usage_stats.prompt_tokens
        self.usage.total_tokens += step_usage_stats.total_tokens
        # Track server-reported context tokens for budget enforcement
        if step_usage_stats.prompt_tokens is not None and step_usage_stats.prompt_tokens > 0:
            self.usage.context_tokens = step_usage_stats.prompt_tokens
        # Token budget enforcement: check after each LLM call
        budget_decision = self.token_budget.check(
            step_tokens=step_usage_stats.prompt_tokens + step_usage_stats.completion_tokens,
            total_run_tokens=self.usage.total_tokens,
            current_context_tokens=step_usage_stats.prompt_tokens,
        )
        if budget_decision.exceeded:
            # a loop that has compaction (v3) defers a
            # context_window ratio trip to its own post-step compaction —
            # the stop fires only if the context is still above the limit
            # after the attempt. v2 has no compaction and stops here as
            # before. An EXPLICIT ratio is never deferred: the app set its
            # own limit, and the run stops there.
            if (
                budget_decision.budget_type == "context_window"
                and getattr(self, "compaction_defers_ratio_stop", False)
                and not self.token_budget.context_ratio_is_explicit
            ):
                self._pending_ratio_trip = budget_decision.reason
                self.logger.warning(
                    f"Context above the ratio floor; deferring the stop to compaction: {budget_decision.reason}"
                )
                return
            from letta.schemas.letta_stop_reason import LettaStopReason, StopReasonType
            self.stop_reason = LettaStopReason(stop_reason=StopReasonType.max_tokens_exceeded.value)
            self.should_continue = False
            self._budget_exceeded = True
            self.logger.warning(f"Token budget exceeded: {budget_decision.reason}")
            # the notice says a budget trip writes run_limit_tripped —
            # this accumulation path is the one the per-step sites miss
            await _sec.audit_run_limit_trip(self, budget_decision.reason)
        # Aggregate cache and reasoning token fields (handle None values)
        if step_usage_stats.cached_input_tokens is not None:
            self.usage.cached_input_tokens = (self.usage.cached_input_tokens or 0) + step_usage_stats.cached_input_tokens
        if step_usage_stats.cache_write_tokens is not None:
            self.usage.cache_write_tokens = (self.usage.cache_write_tokens or 0) + step_usage_stats.cache_write_tokens
        if step_usage_stats.reasoning_tokens is not None:
            self.usage.reasoning_tokens = (self.usage.reasoning_tokens or 0) + step_usage_stats.reasoning_tokens

    @trace_method
    async def _handle_ai_response(
        self,
        tool_call: ToolCall,
        valid_tool_names: list[str],
        agent_state: AgentState,
        tool_rules_solver: ToolRulesSolver,
        usage: UsageStatistics,
        reasoning_content: list[TextContent | ReasoningContent | RedactedReasoningContent | OmittedReasoningContent] | None = None,
        pre_computed_assistant_message_id: str | None = None,
        step_id: str | None = None,
        initial_messages: list[Message] | None = None,
        agent_step_span: Span | None = None,
        is_final_step: bool | None = None,
        run_id: str | None = None,
        step_metrics: StepMetrics = None,
        is_approval: bool | None = None,
        is_denial: bool | None = None,
        denial_reason: str | None = None,
        the_cut: str | None = None,
    ) -> tuple[list[Message], bool, LettaStopReason | None]:
        """
        Handle the final AI response once streaming completes, execute / validate the
        tool call, decide whether we should keep stepping, and persist state.
        """
        tool_call_id: str = tool_call.id or f"call_{uuid.uuid4().hex[:8]}"

        # A stored call that waited for a person can be older than this check. If it
        # can't be read, it doesn't run, whatever the person said.
        if is_approval and not can_be_read(tool_call, agent_state.tools):
            is_denial, denial_reason = True, UNREADABLE_RESULT

        if is_denial:
            continue_stepping = True
            stop_reason = None
            tool_call_messages = create_letta_messages_from_llm_response(
                agent_id=agent_state.id,
                model=agent_state.llm_config.model,
                function_name=tool_call.function.name,
                function_arguments={},
                tool_execution_result=ToolExecutionResult(status="error"),
                tool_call_id=tool_call_id,
                function_response=f"Error: request to call tool denied. User reason: {denial_reason}",
                timezone=agent_state.timezone,
                continue_stepping=continue_stepping,
                heartbeat_reason=f"{NON_USER_MSG_PREFIX}Continuing: user denied request to call tool.",
                reasoning_content=None,
                pre_computed_assistant_message_id=None,
                step_id=step_id,
                is_approval_response=True,
                run_id=run_id,
            )
            messages_to_persist = (initial_messages or []) + tool_call_messages

            for message in messages_to_persist:
                message.step_id = step_id
                message.run_id = run_id

            self._needs_its_lock()
            persisted_messages = await self.message_manager.create_many_messages_async(
                messages_to_persist,
                actor=self.actor,
                run_id=run_id,
                project_id=agent_state.project_id,
                template_id=agent_state.template_id,
            )
            return persisted_messages, continue_stepping, stop_reason

        # Before every check, and before a person sees it: did the model finish the
        # call, and can it be read? If not, only the user's message is stored.
        refused = await end_a_turn_of_an_older_type(self, tool_call, the_cut, agent_state.tools, step_id, run_id)
        if refused is not None:
            for message in initial_messages or []:
                message.step_id = step_id
                message.run_id = run_id
            self._needs_its_lock()
            persisted_messages = await self.message_manager.create_many_messages_async(
                initial_messages or [], actor=self.actor, run_id=run_id, project_id=agent_state.project_id, template_id=agent_state.template_id
            )
            return persisted_messages, False, refused

        # 1.  Parse and validate the tool-call envelope
        tool_call_name: str = tool_call.function.name

        tool_args = read_tool_call_arguments(
            tool_call.function.arguments, may_be_empty=takes_no_parameters(tool_call_name, agent_state.tools)
        )
        # v0.16.41: canonicalize BEFORE the canary check, the
        # policy check, the approval request and execution — the executor's
        # rewrite used to decode values the checks never saw.
        _v2_tool_schema = None
        try:
            _t = next((t for t in agent_state.tools if t.name == tool_call_name), None)
            if _t is not None and _t.json_schema:
                _v2_tool_schema = _t.json_schema
        except Exception:
            _v2_tool_schema = None
        tool_args = canonicalize_tool_args(tool_args, _v2_tool_schema)
        request_heartbeat: bool = _pop_heartbeat(tool_args)
        tool_args.pop(INNER_THOUGHTS_KWARG, None)

        log_telemetry(
            self.logger,
            "_handle_ai_response execute tool start",
            tool_name=tool_call_name,
            tool_args=tool_args,
            tool_call_id=tool_call_id,
            request_heartbeat=request_heartbeat,
        )

        # Security: check tool call policy FIRST.
        # v0.16.37: order is load-bearing —
        #   1. canary check (a canary-bearing call is blocked outright; it
        #      must NEVER be shown to a human as an approval request)
        #   2. require_approval (the call shown to the human is the exact
        #      call that executes; approval waives ONLY the approval rule)
        #   3. deny (on the approved call, waive_approval lets deny rules
        #      below the approval rule still fire)
        #   4. tool-rule approval (RequiresApprovalToolRule)
        #   5. execute
        # Previously require_approval was unreachable dead code: the engine
        # returned allowed=False for it, so the deny branch consumed it.
        policy_decision = await _sec.check_policy(
            self, tool_call_name, tool_args, step_id, run_id,
            waive_approval=bool(is_approval),
        )
        if self.canary_checker.check(tool_args) or self.canary_checker.check_text(getattr(tool_call.function, "arguments", None)):
            # Security: canary detected in tool arguments — prompt exfiltration attempt
            # (v0.16.44: also the RAW string, before every early return).
            # Record the call id and persist the call with the marker as
            # its function_arguments — the canary never reaches a read
            # path, and the tool never executes.
            if not hasattr(self, "_security_blocked_tool_call_ids"):
                self._security_blocked_tool_call_ids = set()
            self._security_blocked_tool_call_ids.add(tool_call_id)
            tool_execution_result = ToolExecutionResult(
                status="error",
                func_return="Tool call blocked: potential prompt exfiltration detected.",
            )
            # Audit log: canary detected
            await _ah.log_canary_detected(self.audit_logger, self.agent_id, self.actor, tool_call_name, step_id, run_id, attribution=self.attribution)
            tool_call_messages = create_letta_messages_from_llm_response(
                agent_id=agent_state.id,
                model=agent_state.llm_config.model,
                function_name=tool_call_name,
                function_arguments=json.loads(_sec.BLOCKED_ARGS_REDACTION_MARKER),
                tool_execution_result=tool_execution_result,
                tool_call_id=tool_call_id,
                function_response=tool_execution_result.func_return,
                timezone=agent_state.timezone,
                continue_stepping=True,
                heartbeat_reason=f"{NON_USER_MSG_PREFIX}Continuing: tool call blocked (potential prompt exfiltration).",
                reasoning_content=reasoning_content,
                pre_computed_assistant_message_id=pre_computed_assistant_message_id,
                step_id=step_id,
                run_id=run_id,
                is_approval_response=False,
            )
            messages_to_persist = (initial_messages or []) + tool_call_messages
            for message in messages_to_persist:
                message.step_id = step_id
                message.run_id = run_id
            self._needs_its_lock()
            persisted_messages = await self.message_manager.create_many_messages_async(
                messages_to_persist, actor=self.actor, run_id=run_id, project_id=agent_state.project_id, template_id=agent_state.template_id
            )
            # v3 parity: after a canary block the model sees the block
            # message and the loop continues, stop reason None — v3's
            # blocked call flows through _decide_continuation
            # (letta_agent_v3.py ~2807-2814) and the aggregate return
            # defaults the stop reason to None (letta_agent_v3.py
            # ~2874-2889).
            return persisted_messages, True, None
        elif policy_decision.action == "require_approval" and not is_approval:
            # Policy requires approval — same code path as RequiresApprovalToolRule
            # SKIP the ToolRulesSolver approval check to prevent double approval
            tool_args[REQUEST_HEARTBEAT_PARAM] = request_heartbeat
            approval_messages = create_approval_request_message_from_llm_response(
                agent_id=agent_state.id,
                model=agent_state.llm_config.model,
                requested_tool_calls=[
                    ToolCall(id=tool_call_id, function=FunctionCall(name=tool_call_name, arguments=json.dumps(tool_args)))
                ],
                reasoning_content=reasoning_content,
                pre_computed_assistant_message_id=pre_computed_assistant_message_id,
                step_id=step_id,
                run_id=run_id,
            )
            messages_to_persist = (initial_messages or []) + approval_messages
            continue_stepping = False
            stop_reason = LettaStopReason(stop_reason=StopReasonType.requires_approval.value)
            # Audit log: approval requested by policy
            await _ah.log_tool_approval_requested(
                self.audit_logger, self.agent_id, self.actor,
                tool_call_name, "policy: approval_required_tools",
                step_id, run_id,
                attribution=self.attribution,
            )
        elif not policy_decision.allowed:
            tool_execution_result = ToolExecutionResult(
                status="error",
                func_return=f"Tool '{tool_call_name}' is denied by the security policy. {policy_decision.reason}",
            )
            # Audit log: tool denied by policy
            await _ah.log_tool_denied(
                self.audit_logger, self.agent_id, self.actor,
                tool_call_name, policy_decision.reason,
                step_id, run_id,
                matched_rule=policy_decision.matched_rule,
                attribution=self.attribution,
            )
            # (v0.16.44, the canary completion): persist the denial like
            # the canary branch does — the arguments are not sensitive
            # (the policy saw and allowed their shape), the denial result
            # is what the model must see — and return without executing.
            # Before, this branch never reached storage and the step
            # crashed with an UnboundLocalError after the chain.
            tool_call_messages = create_letta_messages_from_llm_response(
                agent_id=agent_state.id,
                model=agent_state.llm_config.model,
                function_name=tool_call_name,
                function_arguments=tool_args,
                tool_execution_result=tool_execution_result,
                tool_call_id=tool_call_id,
                function_response=tool_execution_result.func_return,
                timezone=agent_state.timezone,
                continue_stepping=True,
                heartbeat_reason=f"{NON_USER_MSG_PREFIX}Continuing: tool call denied by the security policy.",
                reasoning_content=reasoning_content,
                pre_computed_assistant_message_id=pre_computed_assistant_message_id,
                step_id=step_id,
                run_id=run_id,
                is_approval_response=False,
            )
            messages_to_persist = (initial_messages or []) + tool_call_messages
            for message in messages_to_persist:
                message.step_id = step_id
                message.run_id = run_id
            self._needs_its_lock()
            persisted_messages = await self.message_manager.create_many_messages_async(
                messages_to_persist, actor=self.actor, run_id=run_id, project_id=agent_state.project_id, template_id=agent_state.template_id
            )
            return persisted_messages, True, None
        elif not is_approval and tool_rules_solver.is_requires_approval_tool(tool_call_name):
            tool_args[REQUEST_HEARTBEAT_PARAM] = request_heartbeat
            approval_messages = create_approval_request_message_from_llm_response(
                agent_id=agent_state.id,
                model=agent_state.llm_config.model,
                requested_tool_calls=[
                    ToolCall(id=tool_call_id, function=FunctionCall(name=tool_call_name, arguments=json.dumps(tool_args)))
                ],
                reasoning_content=reasoning_content,
                pre_computed_assistant_message_id=pre_computed_assistant_message_id,
                step_id=step_id,
                run_id=run_id,
            )
            messages_to_persist = (initial_messages or []) + approval_messages
            continue_stepping = False
            stop_reason = LettaStopReason(stop_reason=StopReasonType.requires_approval.value)
        else:
            # 2.  Execute the tool (or synthesize an error result if disallowed).
            # (v0.16.44, the canary completion): a security-blocked call
            # keeps its error result — it is never executed here.
            tool_rule_violated = tool_call_name not in valid_tool_names and not is_approval
            if tool_call_id in getattr(self, "_security_blocked_tool_call_ids", set()):
                pass  # the canary error result stands; never execute
            elif tool_rule_violated:
                tool_execution_result = _build_rule_violation_result(tool_call_name, valid_tool_names, tool_rules_solver)
                # Audit log: tool denied by rule
                await _ah.log_tool_denied(
                    self.audit_logger, self.agent_id, self.actor,
                    tool_call_name, "tool_rule_violation",
                    step_id, run_id,
                    attribution=self.attribution,
                )
            else:
                # Track tool execution time
                tool_start_time = get_utc_timestamp_ns()
                target_tool = next((x for x in agent_state.tools if x.name == tool_call_name), None)

                tool_execution_result = await self._execute_tool(
                    target_tool=target_tool,
                    tool_args=tool_args,
                    agent_state=agent_state,
                    agent_step_span=agent_step_span,
                    step_id=step_id,
                )
                # Security: append audit warning from policy engine (e.g., secret detected)
                if policy_decision.audit_warning:
                    tool_execution_result.func_return = (
                        (str(tool_execution_result.func_return) if tool_execution_result.func_return else "")
                        + "\n\n[SECURITY WARNING] " + policy_decision.audit_warning
                    )
                tool_end_time = get_utc_timestamp_ns()

                # Store tool execution time in metrics
                step_metrics.tool_execution_ns = tool_end_time - tool_start_time

                # Audit log: tool executed (with category classification)
                await _ah.log_tool_executed(
                    self.audit_logger, self.agent_id, self.actor,
                    tool_call_id, tool_call_name,
                    step_id, run_id,
                    attribution=self.attribution,
                )

                # Record tool call for observability
                try:
                    await self.tool_call_recorder.record_tool_call(
                        step_id=step_id,
                        agent_id=self.agent_id,
                        organization_id=self.actor.organization_id if self.actor else None,
                        tool_name=tool_call_name,
                        tool_args=tool_args,
                        tool_result=str(tool_execution_result.func_return) if tool_execution_result.func_return else None,
                        duration_ns=tool_end_time - tool_start_time,
                        success=tool_execution_result.success_flag,
                    )
                except Exception as _rec_err:
                    self.logger.warning(f"Failed to record tool call: {describe_error(_rec_err)}")

                # OTel: tool executed (skip for denials and client returns — they don't reach here)
                _sri.record_tool_executed(self, tool_name=tool_call_name, tool_args=tool_args, tool_result=str(tool_execution_result.func_return) if tool_execution_result.func_return else None, duration_ns=tool_end_time - tool_start_time, success=tool_execution_result.success_flag)

            log_telemetry(
                self.logger,
                "_handle_ai_response execute tool finish",
                tool_execution_result=tool_execution_result,
                tool_call_id=tool_call_id,
            )

            # 3.  Prepare the function-response payload
            truncate = tool_call_name not in {"conversation_search", "conversation_search_date", "archival_memory_search"}
            return_char_limit = next(
                (t.return_char_limit for t in agent_state.tools if t.name == tool_call_name),
                None,
            )
            function_response_string = validate_function_response(
                tool_execution_result.func_return,
                return_char_limit=return_char_limit,
                truncate=truncate,
            )
            self.last_function_response = package_function_response(
                was_success=tool_execution_result.success_flag,
                response_string=function_response_string,
                timezone=agent_state.timezone,
            )

            # 4.  Decide whether to keep stepping  (focal section simplified)
            continue_stepping, heartbeat_reason, stop_reason = self._decide_continuation(
                agent_state=agent_state,
                request_heartbeat=request_heartbeat,
                tool_call_name=tool_call_name,
                tool_rule_violated=tool_rule_violated,
                tool_rules_solver=tool_rules_solver,
                is_final_step=is_final_step,
            )

            # 5.  Create messages (step was already created at the beginning).
            # (v0.16.44, the canary completion): a security-blocked call's
            # stored function_arguments are the redaction marker — no read
            # path ever sees the canary.
            from letta.security.agent_security import BLOCKED_ARGS_REDACTION_MARKER

            _stored_args = (
                json.loads(BLOCKED_ARGS_REDACTION_MARKER)
                if tool_call_id in getattr(self, "_security_blocked_tool_call_ids", set())
                else tool_args
            )
            tool_call_messages = create_letta_messages_from_llm_response(
                agent_id=agent_state.id,
                model=agent_state.llm_config.model,
                function_name=tool_call_name,
                function_arguments=_stored_args,
                tool_execution_result=tool_execution_result,
                tool_call_id=tool_call_id,
                function_response=function_response_string,
                timezone=agent_state.timezone,
                continue_stepping=continue_stepping,
                heartbeat_reason=heartbeat_reason,
                reasoning_content=reasoning_content,
                pre_computed_assistant_message_id=pre_computed_assistant_message_id,
                step_id=step_id,
                run_id=run_id,
                is_approval_response=is_approval or is_denial,
            )
            messages_to_persist = (initial_messages or []) + tool_call_messages

        for message in messages_to_persist:
            message.step_id = step_id
            message.run_id = run_id

        self._needs_its_lock()
        persisted_messages = await self.message_manager.create_many_messages_async(
            messages_to_persist, actor=self.actor, run_id=run_id, project_id=agent_state.project_id, template_id=agent_state.template_id
        )

        return persisted_messages, continue_stepping, stop_reason

    @trace_method
    def _decide_continuation(
        self,
        agent_state: AgentState,
        request_heartbeat: bool,
        tool_call_name: str,
        tool_rule_violated: bool,
        tool_rules_solver: ToolRulesSolver,
        is_final_step: bool | None,
    ) -> tuple[bool, str | None, LettaStopReason | None]:
        continue_stepping = request_heartbeat
        heartbeat_reason: str | None = None
        stop_reason: LettaStopReason | None = None

        if tool_rule_violated:
            continue_stepping = True
            heartbeat_reason = f"{NON_USER_MSG_PREFIX}Continuing: tool rule violation."
        else:
            tool_rules_solver.register_tool_call(tool_call_name)

            if tool_rules_solver.is_terminal_tool(tool_call_name):
                if continue_stepping:
                    stop_reason = LettaStopReason(stop_reason=StopReasonType.tool_rule.value)
                continue_stepping = False

            elif tool_rules_solver.has_children_tools(tool_call_name):
                continue_stepping = True
                heartbeat_reason = f"{NON_USER_MSG_PREFIX}Continuing: child tool rule."

            elif tool_rules_solver.is_continue_tool(tool_call_name):
                continue_stepping = True
                heartbeat_reason = f"{NON_USER_MSG_PREFIX}Continuing: continue tool rule."

        # – hard stop overrides –
        if is_final_step:
            continue_stepping = False
            stop_reason = LettaStopReason(stop_reason=StopReasonType.max_steps.value)
        else:
            uncalled = tool_rules_solver.get_uncalled_required_tools(available_tools=set([t.name for t in agent_state.tools]))
            if not continue_stepping and uncalled:
                continue_stepping = True
                heartbeat_reason = f"{NON_USER_MSG_PREFIX}Continuing, user expects these tools: [{', '.join(uncalled)}] to be called still."

                stop_reason = None  # reset – we’re still going

        return continue_stepping, heartbeat_reason, stop_reason

    @trace_method
    async def _execute_tool(
        self,
        target_tool: Tool,
        tool_args: JsonDict,
        agent_state: AgentState,
        agent_step_span: Span | None = None,
        step_id: str | None = None,
    ) -> "ToolExecutionResult":
        """
        Executes a tool and returns the ToolExecutionResult.
        """
        from letta.schemas.tool_execution_result import ToolExecutionResult

        # Check for None before accessing attributes
        if not target_tool:
            return ToolExecutionResult(
                func_return="Tool not found",
                status="error",
            )

        tool_name = target_tool.name

        # TODO: This temp. Move this logic and code to executors

        if agent_step_span:
            start_time = get_utc_timestamp_ns()
            agent_step_span.add_event(name="tool_execution_started")

        # Use pre-decrypted environment variable values (populated in from_orm_async)
        sandbox_env_vars = {var.key: var.value or "" for var in agent_state.secrets}
        tool_execution_manager = ToolExecutionManager(
            agent_state=agent_state,
            message_manager=self.message_manager,
            run_manager=self.run_manager,
            agent_manager=self.agent_manager,
            block_manager=self.block_manager,
            passage_manager=self.passage_manager,
            sandbox_env_vars=sandbox_env_vars,
            actor=self.actor,
            attribution=self.attribution,
        )
        # TODO: Integrate sandbox result
        # the tool arguments are a payload: they are recorded only when
        # provider trace capture is on. With it off, the event carries
        # the tool's NAME only.
        if _payload_capture_enabled():
            log_event(name=f"start_{tool_name}_execution", attributes=tool_args)
        else:
            log_event(name=f"start_{tool_name}_execution", attributes={"tool_name": tool_name})
        tool_execution_result = await tool_execution_manager.execute_tool_async(
            function_name=tool_name,
            function_args=tool_args,
            tool=target_tool,
            step_id=step_id,
        )
        if agent_step_span:
            end_time = get_utc_timestamp_ns()
            agent_step_span.add_event(
                name="tool_execution_completed",
                attributes={
                    "tool_name": target_tool.name,
                    "duration_ms": ns_to_ms(end_time - start_time),
                    "success": tool_execution_result.success_flag,
                    "tool_type": target_tool.tool_type,
                    "tool_id": target_tool.id,
                },
            )
        # the tool RESULT is a payload (it can carry whatever the tool
        # returned): recorded only when provider trace capture is on.
        if _payload_capture_enabled():
            log_event(name=f"finish_{tool_name}_execution", attributes=tool_execution_result.model_dump())
        else:
            log_event(
                name=f"finish_{tool_name}_execution",
                attributes={
                    "tool_name": tool_name,
                    "success": tool_execution_result.success_flag,
                    "status": tool_execution_result.status,
                },
            )
        return tool_execution_result

    async def _keep_the_finished_steps(self, in_context_messages: list[Message], new_letta_messages: list[Message], store: bool) -> list[Message]:
        """A stopped turn's finished steps stay in the context, unless another turn has changed it since."""
        the_messages = in_context_messages + new_letta_messages
        if store and new_letta_messages:
            the_agent = await self.agent_manager.get_agent_by_id_async(agent_id=self.agent_state.id, actor=self.actor, include_relationships=[])
            if the_agent.message_ids == self.agent_state.message_ids:
                self.agent_state.message_ids = [m.id for m in the_messages]
                await self.agent_manager.update_message_ids_async(
                    agent_id=self.agent_state.id, message_ids=self.agent_state.message_ids, actor=self.actor
                )
        return the_messages

    @trace_method
    async def summarize_conversation_history(
        self,
        in_context_messages: list[Message],
        new_letta_messages: list[Message],
        total_tokens: int | None = None,
        force: bool = False,
        run_id: str | None = None,
        step_id: str | None = None,
    ) -> list[Message]:
        self._needs_its_lock()
        # a stopped turn makes no summary, and its old list must not take the place of a newer turn
        if run_id and await self._check_run_cancellation(run_id):
            return await self._keep_the_finished_steps(in_context_messages, new_letta_messages, store=not force)
        self.logger.warning("Running deprecated v2 summarizer. This should be removed in the future.")
        # always skip summarization if last message is an approval request message
        skip_summarization = False
        latest_messages = in_context_messages + new_letta_messages
        if latest_messages[-1].role == "approval" and len(latest_messages[-1].tool_calls) > 0:
            skip_summarization = True

        # If total tokens is reached, we truncate down
        # TODO: This can be broken by bad configs, e.g. lower bound too high, initial messages too fat, etc.
        # TODO: `force` and `clear` seem to no longer be used, we should remove
        if not skip_summarization:
            try:
                if force or (total_tokens and total_tokens > self.agent_state.llm_config.context_window):
                    self.logger.warning(
                        f"Total tokens {total_tokens} exceeds configured max tokens {self.agent_state.llm_config.context_window}, forcefully clearing message history."
                    )
                    new_in_context_messages, _updated = await self.summarizer.summarize(
                        in_context_messages=in_context_messages,
                        new_letta_messages=new_letta_messages,
                        force=True,
                        clear=True,
                        run_id=run_id,
                        step_id=step_id,
                    )
                else:
                    # NOTE (Sarah): Seems like this is doing nothing?
                    self.logger.info(
                        f"Total tokens {total_tokens} does not exceed configured max tokens {self.agent_state.llm_config.context_window}, passing summarizing w/o force."
                    )
                    new_in_context_messages, _updated = await self.summarizer.summarize(
                        in_context_messages=in_context_messages,
                        new_letta_messages=new_letta_messages,
                        run_id=run_id,
                        step_id=step_id,
                    )
            except Exception as e:
                self.logger.error(f"Failed to summarize conversation history: {describe_error(e)}")
                new_in_context_messages = in_context_messages + new_letta_messages
        else:
            new_in_context_messages = in_context_messages + new_letta_messages

        # stopped while the summary was written: the same
        if run_id and await self._check_run_cancellation(run_id):
            return await self._keep_the_finished_steps(in_context_messages, new_letta_messages, store=not force)

        message_ids = [m.id for m in new_in_context_messages]
        await self.agent_manager.update_message_ids_async(
            agent_id=self.agent_state.id,
            message_ids=message_ids,
            actor=self.actor,
        )
        self.agent_state.message_ids = message_ids

        return new_in_context_messages

    def _record_step_metrics(
        self,
        *,
        step_id: str,
        step_metrics: StepMetrics,
        run_id: str | None = None,
    ):
        task = safe_create_task(
            self.step_manager.record_step_metrics_async(
                actor=self.actor,
                step_id=step_id,
                llm_request_ns=step_metrics.llm_request_ns,
                tool_execution_ns=step_metrics.tool_execution_ns,
                step_ns=step_metrics.step_ns,
                agent_id=self.agent_state.id,
                run_id=run_id,
                project_id=self.agent_state.project_id,
                template_id=self.agent_state.template_id,
                base_template_id=self.agent_state.base_template_id,
            ),
            label="record_step_metrics",
        )
        return task

    @trace_method
    async def _log_request(
        self,
        request_start_timestamp_ns: int,
        request_span: "Span | None",
        job_update_metadata: dict | None,
        is_error: bool,
        run_id: str | None = None,
    ):
        if request_start_timestamp_ns:
            now_ns, now = get_utc_timestamp_ns(), get_utc_time()
            duration_ns = now_ns - request_start_timestamp_ns
            if request_span:
                request_span.add_event(name="letta_request_ms", attributes={"duration_ms": ns_to_ms(duration_ns)})
            await self._update_agent_last_run_metrics(now, ns_to_ms(duration_ns))
            # if settings.track_agent_run and run_id:
            #    await self.job_manager.record_response_duration(run_id, duration_ns, self.actor)
            #    await self.job_manager.safe_update_job_status_async(
            #        job_id=run_id,
            #        new_status=JobStatus.failed if is_error else JobStatus.completed,
            #        actor=self.actor,
            #        stop_reason=self.stop_reason.stop_reason if self.stop_reason else StopReasonType.error,
            #        metadata=job_update_metadata,
            #    )
        if request_span:
            request_span.end()

    @trace_method
    async def _update_agent_last_run_metrics(self, completion_time: datetime, duration_ms: float) -> None:
        if not settings.track_last_agent_run:
            return
        try:
            await self.agent_manager.update_agent_async(
                agent_id=self.agent_state.id,
                agent_update=UpdateAgent(last_run_completion=completion_time, last_run_duration_ms=duration_ms),
                actor=self.actor,
            )
        except Exception as e:
            self.logger.error(f"Failed to update agent's last run metrics: {describe_error(e)}")

    def get_finish_chunks_for_stream(
        self,
        usage: LettaUsageStatistics,
        stop_reason: LettaStopReason | None = None,
    ):
        if stop_reason is None:
            stop_reason = LettaStopReason(stop_reason=StopReasonType.end_turn.value)
        return [
            stop_reason.model_dump_json(),
            usage.model_dump_json(),
            MessageStreamStatus.done.value,
        ]
