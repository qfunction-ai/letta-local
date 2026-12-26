import asyncio
import json
import uuid
from typing import Any, AsyncGenerator, Dict, Iterable, Optional

from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageFunctionToolCall
from opentelemetry.trace import Span

from letta.adapters.letta_llm_adapter import LettaLLMAdapter
from letta.adapters.sglang_native_adapter import SGLangNativeAdapter
from letta.adapters.simple_llm_request_adapter import SimpleLLMRequestAdapter
from letta.adapters.simple_llm_stream_adapter import SimpleLLMStreamAdapter
from letta.agents import agent_hardening as _ah
from letta.agents.helpers import (
    _build_rule_violation_result,
    _load_last_function_response,
    _maybe_get_approval_messages,
    _maybe_get_pending_tool_call_message,
    _prepare_in_context_messages_no_persist_async,
    generate_step_id,
    merge_and_validate_prefilled_args,
)
from letta.agents.letta_agent_v2 import LettaAgentV2
from letta.agents.refused_calls import (
    MAX_UNREADABLE_ANSWERS,
    SortedCalls,
    log_the_refused_calls,
    make_the_unreadable_pair,
    sort_the_calls,
    takes_no_parameters,
    the_messages_without_the_calls,
    the_stop_reason,
    why_this_answer_was_cut_off,
)
from letta.agents.token_budget import enforce_budget_override
from letta.constants import DEFAULT_MAX_STEPS, NON_USER_MSG_PREFIX, REQUEST_HEARTBEAT_PARAM
from letta.errors import (
    ContextWindowExceededError,
    LLMEmptyResponseError,
    LLMError,
    LLMProviderOverloaded,
    LLMRateLimitError,
    LLMRequestStoppedError,
    LLMServerError,
    SystemPromptTokenExceededError,
)
from letta.helpers import ToolRulesSolver
from letta.helpers.datetime_helpers import get_utc_time, get_utc_timestamp_ns
from letta.helpers.step_ceiling import clamp_max_steps
from letta.helpers.tool_execution_helper import enable_strict_mode
from letta.llm_api.kept_thinking import carries_thinking, what_must_stay
from letta.llm_api.llm_client import LLMClient
from letta.llm_api.tool_call_arguments import UNREADABLE_ARGUMENTS, UNREADABLE_RESULT, read_tool_call_arguments
from letta.local_llm.constants import INNER_THOUGHTS_KWARG
from letta.log import describe_error
from letta.observability import step_recorder_integration as _sri
from letta.orm.errors import NoResultFound
from letta.otel.tracing import trace_method
from letta.schemas.agent import AgentState
from letta.schemas.enums import LLMCallType, MessageRole
from letta.schemas.letta_message import (
    ApprovalReturn,
    CompactionStats,
    EventMessage,
    LettaErrorMessage,
    LettaMessage,
    MessageType,
    SecurityFlagMessage,
    SummaryMessage,
    ToolCallDelta,
    extract_compaction_stats_from_packed_json,
)
from letta.schemas.letta_message_content import OmittedReasoningContent, ReasoningContent, RedactedReasoningContent, TextContent
from letta.schemas.letta_request import ClientSkillSchema, ClientToolSchema
from letta.schemas.letta_response import LettaResponse, TurnTokenData
from letta.schemas.letta_stop_reason import LettaStopReason, StopReasonType
from letta.schemas.message import Message, MessageCreate, ToolReturn
from letta.schemas.openai.chat_completion_response import ChoiceLogprobs, ToolCall, ToolCallDenial, UsageStatistics
from letta.schemas.provider_trace import BillingContext
from letta.schemas.step import StepProgression
from letta.schemas.step_metrics import StepMetrics
from letta.schemas.tool_execution_result import ToolExecutionResult
from letta.schemas.user import User
from letta.security import agent_security as _sec, audit_helpers as _ah_audit, output_filter as _outf
from letta.security.agent_security import stop_reason_for_trip
from letta.security.arg_canonicalizer import canonicalize_tool_args
from letta.security.canary_output_filter import without_the_canary
from letta.server.rest_api.utils import (
    create_approval_request_message_from_llm_response,
    create_letta_messages_from_llm_response,
    create_parallel_tool_messages_from_llm_response,
    create_tool_returns_for_denials,
)
from letta.services.conversation_manager import ConversationManager
from letta.services.helpers.tool_parser_helper import runtime_override_tool_json_schema
from letta.services.llm_router import get_llm_routing_client
from letta.services.provider_manager import AUTO_MODE_HANDLES
from letta.services.summarizer.compact import compact_messages
from letta.services.summarizer.summarizer_config import CompactionSettings
from letta.services.summarizer.summarizer_sliding_window import count_tokens
from letta.services.summarizer.thresholds import get_compaction_trigger_threshold
from letta.settings import settings, summarizer_settings
from letta.system import package_function_response
from letta.utils import safe_create_task_with_return, validate_function_response

# `_step` says so to its callers, between the pieces of an answer
THE_STEP_IS_STORED = object()

# Visible notice emitted when a prompt-mode turn ends empty after the
# bounded continuation nudge (model produced reasoning but no tool call
# and no message output). Persisted AND streamed so clients get
# something instead of silent nothing (the teaching-app consumer's residual #2).
EMPTY_RESPONSE_NOTICE = (
    "[No response: the model produced reasoning but no tool call or "
    "message output. Re-run the turn or rephrase.]"
)


def _the_answers(approval_request: Message, approval_response: Message) -> tuple[set[str], dict[str, ApprovalReturn]]:
    """The approved call ids, and the denials by call id.

    An answer may name the request's MESSAGE id, which stands for its first
    call (the older form). A call that is both approved and denied is denied.
    """
    the_answers = [a for a in approval_response.approvals or [] if isinstance(a, ApprovalReturn)]

    def _the_call_id(an_answer) -> str:
        return approval_request.tool_calls[0].id if an_answer.tool_call_id.startswith("message-") else an_answer.tool_call_id

    denies = {_the_call_id(a): a for a in the_answers if not a.approve}
    return {_the_call_id(a) for a in the_answers if a.approve} - set(denies), denies


def _one_call_for_each_id(
    tool_calls: list[ToolCall], is_approval_response: bool | None, the_used_ids: Iterable[str] = ()
) -> list[ToolCall]:
    """Every decision about a call is kept under the call's id, and a model can send one id twice, or none.

    A new call gets an id of its own, also if an earlier call of the conversation had it:
    a second yes to that one must not count for this one. A stored request can't change
    any more: there only the first call with an id counts.
    """
    the_ids: set[str] = set() if is_approval_response else set(the_used_ids)
    the_calls = []
    for tc in tool_calls:
        if tc.id in the_ids and is_approval_response:
            continue
        if not tc.id or tc.id in the_ids:
            tc = tc.model_copy(update={"id": f"call_{uuid.uuid4().hex[:24]}"})
        the_ids.add(tc.id)
        the_calls.append(tc)
    return the_calls


def _extract_approval_actions(
    approval_request: Message,
    approval_response: Message,
    messages: list[Message],
) -> tuple[list[ChatCompletionMessageFunctionToolCall], list[ToolCallDenial], list[ToolReturn]]:
    """v0.16.38: extract the actions named by an approval response.

    Extracted verbatim from _step's approval branch so it can be unit-tested
    directly. Pure function of its inputs — no self state. The
    genuine-approval gate (_maybe_get_approval_messages) and the
    malformed-response validation (touches self.stop_reason) remain in
    _step.

    Binding semantics (v0.16.37):
      - only calls whose id appears in the response's approvals are released,
        with the REQUEST's arguments (the response cannot invent args);
      - unknown ids release nothing (validated by the caller as malformed);
      - denied calls become ToolCallDenial records carrying the response's
        reason;
      - ToolReturn entries are client-side executions, passed through as-is.
    """
    # Get tool calls that are pending
    approved_tool_call_ids, denies = _the_answers(approval_request, approval_response)
    tool_calls = [tool_call for tool_call in approval_request.tool_calls if tool_call.id in approved_tool_call_ids]
    pending_tool_call_message = _maybe_get_pending_tool_call_message(messages)
    if pending_tool_call_message:
        tool_calls.extend(pending_tool_call_message.tool_calls)

    # Get tool calls that were denied
    tool_call_denials = [
        ToolCallDenial(**t.model_dump(), reason=denies.get(t.id).reason) for t in approval_request.tool_calls if t.id in denies
    ]

    # Get tool calls that were executed client side
    if approval_response.approvals:
        tool_returns = [r for r in approval_response.approvals if isinstance(r, ToolReturn)]
    else:
        tool_returns = []

    return tool_calls, tool_call_denials, tool_returns


def extract_compaction_stats_from_message(message: Message) -> CompactionStats | None:
    """
    Extract CompactionStats from a Message object's packed content.

    Args:
        message: Message object with packed JSON content

    Returns:
        CompactionStats if found and valid, None otherwise
    """
    try:
        if message.content and len(message.content) == 1:
            text_content = message.content[0].text
            return extract_compaction_stats_from_packed_json(text_content)
    except AttributeError:
        pass
    return None


class LettaAgentV3(LettaAgentV2):
    # v3 has compaction, so a default-floor context_window
    # ratio trip defers to the post-step compaction (see
    # _update_global_usage_stats and the post-step check below).
    compaction_defers_ratio_stop = True

    """
    Similar to V2, but stripped down / simplified, while also generalized:
    * Supports non-tool returns
    * No inner thoughts in kwargs
    * No heartbeats (loops happen on tool calls)

    TODOs:
    * Support tool rules
    * Support Gemini / OpenAI client
    """

    def __init__(
        self,
        agent_state: AgentState,
        actor: User,
        conversation_id: str | None = None,
        attribution=None,
    ):
        super().__init__(agent_state, actor, attribution=attribution)
        # Set conversation_id after parent init (which calls _initialize_state)
        self.conversation_id = conversation_id

    def _initialize_state(self):
        super()._initialize_state()
        self._initialize_security()
        self._require_tool_call = False
        # Approximate token count for the *current* in-context buffer, used
        # only for proactive summarization / eviction logic. This is derived
        # from per-step usage but can be updated after summarization without
        # affecting step-level telemetry.
        self.context_token_estimate: int | None = None
        self.in_context_messages: list[Message] = []  # in-memory tracker
        # Conversation mode: when set, messages are tracked per-conversation
        self.conversation_id: str | None = None
        # Client-side tools passed in the request (executed by client, not server)
        self.client_tools: list[ClientToolSchema] = []
        # Client-side skills passed in the request (rendered in system prompt)
        self.client_skills: list[ClientSkillSchema] = []
        # Log probabilities from the most recent LLM call (for RL training)
        self.logprobs: ChoiceLogprobs | None = None
        # Multi-turn token tracking for RL training (accumulated across all LLM calls)
        self.turns: list[TurnTokenData] = []
        self.return_token_ids: bool = False
        # v0.16.37: tool call ids blocked by the
        # security layer (canary or policy deny) in the CURRENT step. Set by
        # _handle_ai_response; consumed by the streaming tool-call chunk
        # holdback (redact before yield) and the storage-time arg redaction.
        self._security_blocked_tool_call_ids: set = set()
        self._filled_in_arguments: Dict[str, Optional[str]] = {}

    def _all_tools(self) -> list:
        """The agent's own tools, and those that the caller runs."""
        return [*self.agent_state.tools, *(self.client_tools or [])]

    def _no_step_is_left(self) -> LettaStopReason:
        """If the model was to send a call again, that is what is missing."""
        return LettaStopReason(stop_reason=(StopReasonType.invalid_tool_call if self._the_unreadable_pair else StopReasonType.max_steps).value)

    def _end_or_go_on_after(self, sorted_calls: SortedCalls, new_messages: list[Message]) -> None:
        """A cut-off answer ends the turn. A call that can't be read may be sent again, twice in a turn."""
        if not self.should_continue:
            return  # the calls that are left ended it already, or wait for a person
        if not sorted_calls.cut_off:
            self._unreadable_answers += 1
        if sorted_calls.cut_off or self._unreadable_answers > MAX_UNREADABLE_ANSWERS:
            self.should_continue, self.stop_reason = False, the_stop_reason(sorted_calls)
            return
        the_stored = new_messages[-1] if new_messages and not sorted_calls.good else None
        self._the_unreadable_pair = make_the_unreadable_pair(self.agent_state, sorted_calls.refused, self._all_tools(), the_stored)

    def _give_the_pieces_their_new_ids(self, the_pieces: list) -> None:
        """The caller answers with the id that it sees, so it sees the one that is stored."""
        the_streamed_ids = list(getattr(self, "_the_streamed_ids", {}).values())
        the_new_ids = {
            a_streamed_id: an_id
            for an_id, a_streamed_id in getattr(self, "_the_streamed_ids", {}).items()
            if a_streamed_id and an_id != a_streamed_id and the_streamed_ids.count(a_streamed_id) == 1
        }
        self._the_new_ids = the_new_ids
        for a_chunk in the_pieces if the_new_ids else []:
            for a_piece in (getattr(a_chunk, "tool_call", None), getattr(a_chunk, "tool_calls", None)):
                if getattr(a_piece, "tool_call_id", None) in the_new_ids:
                    a_piece.tool_call_id = the_new_ids[a_piece.tool_call_id]
        for an_id in the_new_ids.values():
            self._the_streamed_ids[an_id] = an_id

    def _redact_tool_call_chunk(self, chunk):
        """ v0.16.37: redact a buffered tool_call chunk before release.

        The chunk was held back during generation; the security verdict is now
        known (self._security_blocked_tool_call_ids). Returns the chunk to
        yield, or None to suppress entirely:
          - complete ToolCall of a blocked call -> args replaced with the
            redaction marker (name and structure kept)
          - ToolCallDelta of a blocked call -> suppressed (a delta is a raw
            args fragment; there is nothing safe to show)
          - clean calls -> untouched, ordering preserved
        """
        blocked = getattr(self, "_security_blocked_tool_call_ids", set())
        blocked = blocked | {getattr(self, "_the_streamed_ids", {}).get(an_id, an_id) for an_id in blocked}
        # a call that was dropped (the second one without parallel calls, or one without a name) met no check
        checked = getattr(self, "_the_streamed_ids", None)
        an_id = getattr(getattr(chunk, "tool_call", None), "tool_call_id", None)
        if checked is not None and an_id is not None and an_id not in checked.values():
            return None
        # A tool rule filled in arguments: the first piece carries those that will
        # run, and the later pieces of the model's own text carry none.
        filled = getattr(self, "_filled_in_arguments", {})
        pieces = [p for p in (getattr(chunk, "tool_call", None), getattr(chunk, "tool_calls", None)) if getattr(p, "tool_call_id", None) in filled]
        if pieces:
            the_arguments, filled[pieces[0].tool_call_id] = filled[pieces[0].tool_call_id], None
            for p in pieces:
                p.arguments = the_arguments
        if not blocked:
            return chunk

        # single tool_call field
        tc = getattr(chunk, "tool_call", None)
        if tc is not None:
            tc_id = getattr(tc, "tool_call_id", None)
            if tc_id in blocked:
                if isinstance(tc, ToolCallDelta):
                    return None
                tc.arguments = _sec.BLOCKED_ARGS_REDACTION_MARKER

        # tool_calls list field
        tcs = getattr(chunk, "tool_calls", None)
        if isinstance(tcs, list):
            kept = []
            for t in tcs:
                if getattr(t, "tool_call_id", None) in blocked:
                    if isinstance(t, ToolCallDelta):
                        continue  # suppress delta of blocked call
                    t.arguments = _sec.BLOCKED_ARGS_REDACTION_MARKER
                kept.append(t)
            if not kept:
                return None
            chunk.tool_calls = kept

        return chunk

    def _compute_tool_return_truncation_chars(self) -> int:
        """Compute a dynamic cap for tool returns in requests.

        Heuristic: ~20% of context window × 4 chars/token, minimum 5k chars.
        This prevents any single tool return from consuming too much context.
        """
        try:
            cap = int(self.agent_state.llm_config.context_window * 0.2 * 4)  # 20% of tokens → chars
        except Exception:
            cap = 5000
        return max(5000, cap)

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

        Overrides V2 to support conversation-scoped messages, conversation-isolated
        blocks, and client-side tools — matching the real execution path in step().

        Args:
            input_messages: List of new messages to process
            client_skills: Optional client-side skills to include in system prompt
            client_tools: Optional client-side tools to merge into tool list
            conversation_id: Optional conversation ID for conversation-scoped context

        Returns:
            dict: The request data that would be sent to the LLM
        """
        from letta.adapters.letta_llm_request_adapter import LettaLLMRequestAdapter

        self._initialize_state()
        self.client_tools = client_tools or []
        self.client_skills = client_skills or []
        self.override_system = override_system
        self.conversation_id = conversation_id

        # Apply conversation-specific block overrides (same as step())
        if conversation_id:
            self.agent_state = await ConversationManager().apply_isolated_blocks_to_agent_state(
                agent_state=self.agent_state,
                conversation_id=conversation_id,
                actor=self.actor,
            )

        in_context_messages, input_messages_to_persist = await _prepare_in_context_messages_no_persist_async(
            input_messages, self.agent_state, self.message_manager, self.actor, None, conversation_id=conversation_id, attribution=self.attribution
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
        request = {}
        async for chunk in response:
            request = chunk
            break

        return request

    @trace_method
    async def step(
        self,
        input_messages: list[MessageCreate],
        max_steps: int = DEFAULT_MAX_STEPS,
        run_id: str | None = None,
        use_assistant_message: bool = True,  # NOTE: not used
        include_return_message_types: list[MessageType] | None = None,
        request_start_timestamp_ns: int | None = None,
        conversation_id: str | None = None,
        client_tools: list[ClientToolSchema] | None = None,
        client_skills: list[ClientSkillSchema] | None = None,
        override_system: str | None = None,
        include_compaction_messages: bool = False,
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
            conversation_id: Optional conversation ID for conversation-scoped messaging
            client_tools: Optional list of client-side tools. When called, execution pauses
                for client to provide tool returns.
            include_compaction_messages: Whether to include SummaryMessage/EventMessage in response
                and use role=summary for stored summary messages.

        Returns:
            LettaResponse: Complete response with all messages and metadata
        """
        self._initialize_state()
        self.conversation_id = conversation_id
        self.client_tools = client_tools or []
        self.client_skills = client_skills or []
        self.override_system = override_system
        # Initialize token budget and reset circuit breaker for this run
        _ah.init_run_hardening(self)

        # Apply conversation-specific block overrides if conversation_id is provided
        if conversation_id:
            self.agent_state = await ConversationManager().apply_isolated_blocks_to_agent_state(
                agent_state=self.agent_state,
                conversation_id=conversation_id,
                actor=self.actor,
            )

        request_span = self._request_checkpoint_start(request_start_timestamp_ns=request_start_timestamp_ns)
        response_letta_messages = []

        # Prepare in-context messages (conversation mode if conversation_id provided)
        curr_in_context_messages, input_messages_to_persist = await _prepare_in_context_messages_no_persist_async(
            input_messages,
            self.agent_state,
            self.message_manager,
            self.actor,
            run_id,
            conversation_id=conversation_id,
            attribution=self.attribution,
        )
        follow_up_messages = []
        if len(input_messages_to_persist) > 1 and input_messages_to_persist[0].role == "approval":
            follow_up_messages = input_messages_to_persist[1:]
            input_messages_to_persist = [input_messages_to_persist[0]]

        self.in_context_messages = curr_in_context_messages

        # Check if we should use SGLang native adapter for multi-turn RL training.
        # Matches handles starting with "sglang/" OR providers named like "*sglang*"
        # (e.g. "slime-sglang" used in training).
        _handle = self.agent_state.llm_config.handle or ""
        _provider = (self.agent_state.llm_config.provider_name or "").lower()
        use_sglang_native = (
            self.agent_state.llm_config.return_token_ids and _handle and (_handle.startswith("sglang/") or "sglang" in _provider)
        )
        self.return_token_ids = use_sglang_native

        if use_sglang_native:
            # Use SGLang native adapter for multi-turn RL training
            llm_adapter = SGLangNativeAdapter(
                llm_client=self.llm_client,
                llm_config=self.agent_state.llm_config,
                model_settings=self.agent_state.model_settings,
                call_type=LLMCallType.agent_step,
                agent_id=self.agent_state.id,
                agent_tags=self.agent_state.tags,
                run_id=run_id,
                org_id=self.actor.organization_id,
                user_id=self.actor.id,
            )
            # Reset turns tracking for this step
            self.turns = []
        else:
            llm_adapter = SimpleLLMRequestAdapter(
                llm_client=self.llm_client,
                llm_config=self.agent_state.llm_config,
                call_type=LLMCallType.agent_step,
                agent_id=self.agent_state.id,
                agent_tags=self.agent_state.tags,
                run_id=run_id,
                org_id=self.actor.organization_id,
                user_id=self.actor.id,
                billing_context=billing_context,
            )

        credit_task = None
        max_steps = clamp_max_steps(max_steps)
        self.run_limits = await _sec.load_run_limits(
            self, compaction_trigger=get_compaction_trigger_threshold(self.agent_state.llm_config), run_id=run_id
        )
        self.token_budget = self.run_limits.budget
        self._pending_ratio_trip = None
        for i in range(max_steps):
            _trip = _sec.check_run_limits(getattr(self, "run_limits", None))
            if _trip is not None:
                self.stop_reason = LettaStopReason(stop_reason=stop_reason_for_trip(_trip))
                self.should_continue = False
                self.logger.warning(f"Run limit exceeded: {_trip}")
                await _sec.audit_run_limit_trip(self, _trip)
                break
            if i == 1 and follow_up_messages:
                input_messages_to_persist = follow_up_messages
                follow_up_messages = []

            # Await credit check from previous iteration before running next step
            if credit_task is not None:
                if not await credit_task:
                    self.should_continue = False
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.insufficient_credits)
                    break
                credit_task = None

            response = self._step(
                # we append input_messages_to_persist since they aren't checkpointed as in-context until the end of the step (may be rolled back)
                messages=list(self.in_context_messages + input_messages_to_persist),
                input_messages_to_persist=input_messages_to_persist,
                llm_adapter=llm_adapter,
                run_id=run_id,
                # use_assistant_message=use_assistant_message,
                include_return_message_types=include_return_message_types,
                request_start_timestamp_ns=request_start_timestamp_ns,
                include_compaction_messages=include_compaction_messages,
                billing_context=billing_context,
            )
            input_messages_to_persist = []  # clear after first step

            async for chunk in response:
                if chunk is not THE_STEP_IS_STORED:
                    response_letta_messages.append(chunk)

            # Check if step was cancelled - break out of the step loop
            if not self.should_continue and self.stop_reason.stop_reason == StopReasonType.cancelled.value:
                break

            # TODO: persist the input messages if successful first step completion
            # TODO: persist the new messages / step / run

            ## Proactive summarization if approaching context limit
            # if (
            #    self.context_token_estimate is not None
            #    and self.context_token_estimate > self.agent_state.llm_config.context_window * SUMMARIZATION_TRIGGER_MULTIPLIER
            #    and not self.agent_state.message_buffer_autoclear
            # ):
            #    self.logger.warning(
            #        f"Step usage ({self.last_step_usage.total_tokens} tokens) approaching "
            #        f"context limit ({self.agent_state.llm_config.context_window}), triggering summarization."
            #    )

            #    in_context_messages = await self.summarize_conversation_history(
            #        in_context_messages=in_context_messages,
            #        new_letta_messages=self.response_messages,
            #        total_tokens=self.context_token_estimate,
            #        force=True,
            #    )

            #    # Clear to avoid duplication in next iteration
            #    self.response_messages = []

            if not self.should_continue:
                break

            # Step succeeded — reset circuit breaker counters
            _ah.record_circuit_breaker_success(self)

            # Fire credit check to run in parallel with loop overhead / next step setup
            credit_task = safe_create_task_with_return(self._check_credits())

            # input_messages_to_persist = []

            if i == max_steps - 1 and self.stop_reason is None:
                self.stop_reason = self._no_step_is_left()

        ## Rebuild context window after stepping (safety net)
        # if not self.agent_state.message_buffer_autoclear:
        #    if self.context_token_estimate is not None:
        #        await self.summarize_conversation_history(
        #            in_context_messages=in_context_messages,
        #            new_letta_messages=self.response_messages,
        #            total_tokens=self.context_token_estimate,
        #            force=False,
        #        )
        #    else:
        #        self.logger.warning(
        #            "Post-loop summarization skipped: last_step_usage is None. "
        #            "No step completed successfully or usage stats were not updated."
        #        )

        if self.stop_reason is None:
            self.stop_reason = LettaStopReason(stop_reason=StopReasonType.end_turn.value)

        # Security: log message_sent when the agent responds to the user
        # (end_turn means the agent produced text output instead of a tool call)
        if self.stop_reason.stop_reason == StopReasonType.end_turn.value:
            await _ah_audit.log_message_sent(self.audit_logger, self.agent_id, self.actor, None, run_id, attribution=self.attribution)

        # construct the response
        response_letta_messages = Message.to_letta_messages_from_list(
            self.response_messages,
            use_assistant_message=False,  # NOTE: set to false
            reverse=False,
            text_is_assistant_message=True,
        )
        if include_return_message_types:
            response_letta_messages = [m for m in response_letta_messages if m.message_type in include_return_message_types]
        # Set context_tokens to expose actual context window usage (vs accumulated prompt_tokens)
        self.usage.context_tokens = self.context_token_estimate
        # v0.16.32: attach accumulated security flags to the final assistant
        # message (live-response surface; derived from the single source).
        if self._security_flags:
            for _m in reversed(response_letta_messages):
                if getattr(_m, "message_type", None) == "assistant_message":
                    _m.security_flags = list(self._security_flags)
                    break
        result = LettaResponse(
            messages=response_letta_messages,
            stop_reason=self.stop_reason,
            usage=self.usage,
            logprobs=self.logprobs,
            turns=self.turns if self.return_token_ids and self.turns else None,
            run_id=run_id,
        )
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
        use_assistant_message: bool = True,  # NOTE: not used
        include_return_message_types: list[MessageType] | None = None,
        request_start_timestamp_ns: int | None = None,
        conversation_id: str | None = None,
        client_tools: list[ClientToolSchema] | None = None,
        client_skills: list[ClientSkillSchema] | None = None,
        override_system: str | None = None,
        include_compaction_messages: bool = False,
        billing_context: BillingContext | None = None,
        openai_responses_websocket: bool = False,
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
            conversation_id: Optional conversation ID for conversation-scoped messaging
            client_tools: Optional list of client-side tools. When called, execution pauses
                for client to provide tool returns.
            openai_responses_websocket: If True, use WebSocket transport for OpenAI Responses API.

        Yields:
            str: JSON-formatted SSE data chunks for each completed step
        """
        self._initialize_state()
        self.conversation_id = conversation_id
        self.client_tools = client_tools or []
        self.client_skills = client_skills or []
        self.override_system = override_system
        # Initialize token budget and reset circuit breaker for this run
        _ah.init_run_hardening(self)
        request_span = self._request_checkpoint_start(request_start_timestamp_ns=request_start_timestamp_ns)
        response_letta_messages = []
        first_chunk = True

        # Apply conversation-specific block overrides if conversation_id is provided
        if conversation_id:
            self.agent_state = await ConversationManager().apply_isolated_blocks_to_agent_state(
                agent_state=self.agent_state,
                conversation_id=conversation_id,
                actor=self.actor,
            )

        # Check if we should use SGLang native adapter for multi-turn RL training
        use_sglang_native = (
            self.agent_state.llm_config.return_token_ids
            and self.agent_state.llm_config.handle
            and self.agent_state.llm_config.handle.startswith("sglang/")
        )
        self.return_token_ids = use_sglang_native

        if stream_tokens:
            llm_adapter = SimpleLLMStreamAdapter(
                llm_client=self.llm_client,
                llm_config=self.agent_state.llm_config,
                call_type=LLMCallType.agent_step,
                agent_id=self.agent_state.id,
                agent_tags=self.agent_state.tags,
                run_id=run_id,
                org_id=self.actor.organization_id,
                user_id=self.actor.id,
                billing_context=billing_context,
                use_openai_responses_websocket=openai_responses_websocket,
            )
            # v0.16.35: thread the reasoning watchdog to the adapter
            # (adapter reads it at interface construction).
            llm_adapter.reasoning_watchdog = getattr(self, "reasoning_watchdog", False)
        elif use_sglang_native:
            # Use SGLang native adapter for multi-turn RL training
            llm_adapter = SGLangNativeAdapter(
                llm_client=self.llm_client,
                llm_config=self.agent_state.llm_config,
                model_settings=self.agent_state.model_settings,
                call_type=LLMCallType.agent_step,
                agent_id=self.agent_state.id,
                agent_tags=self.agent_state.tags,
                run_id=run_id,
                org_id=self.actor.organization_id,
                user_id=self.actor.id,
                billing_context=billing_context,
            )
            # Reset turns tracking for this step
            self.turns = []
        else:
            llm_adapter = SimpleLLMRequestAdapter(
                llm_client=self.llm_client,
                llm_config=self.agent_state.llm_config,
                call_type=LLMCallType.agent_step,
                agent_id=self.agent_state.id,
                agent_tags=self.agent_state.tags,
                run_id=run_id,
                org_id=self.actor.organization_id,
                user_id=self.actor.id,
                billing_context=billing_context,
            )

        _canary_filter = None
        try:
            # Prepare in-context messages (conversation mode if conversation_id provided)
            in_context_messages, input_messages_to_persist = await _prepare_in_context_messages_no_persist_async(
                input_messages,
                self.agent_state,
                self.message_manager,
                self.actor,
                run_id,
                conversation_id=conversation_id,
                attribution=self.attribution,
            )
            follow_up_messages = []
            if len(input_messages_to_persist) > 1 and input_messages_to_persist[0].role == "approval":
                follow_up_messages = input_messages_to_persist[1:]
                input_messages_to_persist = [input_messages_to_persist[0]]

            self.in_context_messages = in_context_messages
            # Parse skill state and add dynamic required-tool rules
            from letta.agents.skill_state import parse_and_strip_skill_state
            parse_and_strip_skill_state(self.in_context_messages, self.tool_rules_solver)
            credit_task = None

            # Security: load policy + canary BEFORE constructing the streaming
            # filter below. The per-step loads in _step() are too late for the
            # filter — it is built once, before the first step, from
            # canary_checker's value (None until load_canary runs). Loads are
            # idempotent (a second call sees the block exists).
            # MUST run after apply_isolated_blocks_to_agent_state (above) so
            # the conversation-scoped agent state is what gets read.
            await _sec.load_tool_call_policy(self)
            await _sec.load_content_validation(self)
            await _sec.load_canary(self)

            # Security: initialize streaming canary filter if canary is configured.
            # The non-streaming step() path filters via apply_output_filters().
            # The streaming path has a known gap — chunks are yielded before
            # the filter runs. This rolling buffer catches canary tokens split
            # across chunk boundaries before they reach the client.
            _the_last_piece: Optional[LettaMessage] = None  # of the text: what is held back goes out under the same id

            async def _the_rest_of_the_text() -> Optional[LettaMessage]:
                if _canary_filter is None or _the_last_piece is None:
                    return None
                the_text, detected = _canary_filter.release()
                if detected:
                    await self._note_the_canary_in_the_answer(_canary_filter, run_id)
                return _the_last_piece.model_copy(update={"content": the_text}) if the_text else None

            _canary_value = getattr(self.canary_checker, "canary_value", None) if hasattr(self, "canary_checker") else None
            if _canary_value:
                from letta.security.canary_output_filter import StreamingCanaryFilter
                _canary_filter = StreamingCanaryFilter(_canary_value)

            max_steps = clamp_max_steps(max_steps)
            self.run_limits = await _sec.load_run_limits(
                self, compaction_trigger=get_compaction_trigger_threshold(self.agent_state.llm_config), run_id=run_id
            )
            self.token_budget = self.run_limits.budget
            self._pending_ratio_trip = None
            for i in range(max_steps):
                _trip = _sec.check_run_limits(getattr(self, "run_limits", None))
                if _trip is not None:
                    self.stop_reason = LettaStopReason(stop_reason=stop_reason_for_trip(_trip))
                    self.should_continue = False
                    self.logger.warning(f"Run limit exceeded: {_trip}")
                    await _sec.audit_run_limit_trip(self, _trip)
                    break
                if i == 1 and follow_up_messages:
                    input_messages_to_persist = follow_up_messages
                    follow_up_messages = []

                # Await credit check from previous iteration before running next step
                if credit_task is not None:
                    if not await credit_task:
                        self.should_continue = False
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.insufficient_credits)
                        break
                    credit_task = None

                response = self._step(
                    # we append input_messages_to_persist since they aren't checkpointed as in-context until the end of the step (may be rolled back)
                    messages=list(self.in_context_messages + input_messages_to_persist),
                    input_messages_to_persist=input_messages_to_persist,
                    llm_adapter=llm_adapter,
                    run_id=run_id,
                    # use_assistant_message=use_assistant_message,
                    include_return_message_types=include_return_message_types,
                    request_start_timestamp_ns=request_start_timestamp_ns,
                    include_compaction_messages=include_compaction_messages,
                    billing_context=billing_context,
                )
                input_messages_to_persist = []  # clear after first step
                async for chunk in response:
                    if chunk is THE_STEP_IS_STORED:
                        # The caller gets the whole of its text now: a summary can follow, and that takes a while
                        if (_the_rest := await _the_rest_of_the_text()) is not None:
                            response_letta_messages.append(_the_rest)
                            yield f"data: {_the_rest.model_dump_json()}\n\n"
                        continue

                    if first_chunk:
                        request_span = self._request_checkpoint_ttft(request_span, request_start_timestamp_ns)

                    # Log chunks with missing id or otid for debugging.
                    # Compaction EventMessage is intentionally metadata-only and may omit otid.
                    is_compaction_event = isinstance(chunk, EventMessage) and chunk.event_type == "compaction"
                    if isinstance(chunk, LettaMessage) and (not chunk.id or not chunk.otid) and not is_compaction_event:
                        self.logger.warning(
                            "Streaming chunk missing id or otid: message_type=%s id=%s otid=%s step_id=%s",
                            chunk.message_type,
                            chunk.id,
                            chunk.otid,
                            chunk.step_id,
                        )

                    # Security: apply streaming canary filter to assistant_message chunks.
                    # The filter uses a rolling buffer to catch canary tokens split
                    # across chunk boundaries. Non-assistant chunks pass through.
                    if _canary_filter and isinstance(chunk, LettaMessage):
                        from letta.schemas.letta_message import MessageType

                        # A call or its result comes when the model has finished its text: the
                        # rest of the text goes first, so that a person can read why it asks.
                        _is_text = chunk.message_type == MessageType.assistant_message
                        _is_thinking = chunk.message_type in (MessageType.reasoning_message, MessageType.hidden_reasoning_message)
                        _is_the_same_text = _is_text and _the_last_piece is not None and chunk.id == _the_last_piece.id
                        if not (_is_thinking or _is_the_same_text) and (_the_rest := await _the_rest_of_the_text()) is not None:
                            response_letta_messages.append(_the_rest)
                            yield f"data: {_the_rest.model_dump_json()}\n\n"

                        if _is_text:
                            _the_last_piece = chunk
                            chunk_content = str(chunk.content) if chunk.content else ""
                            safe_text, detected = _canary_filter.feed(chunk_content)
                            if detected:
                                await self._note_the_canary_in_the_answer(_canary_filter, run_id)
                            if safe_text or detected:
                                # a copy: the stored message is put together from these same pieces
                                chunk = chunk.model_copy(update={"content": safe_text})
                            elif not safe_text and not detected:
                                # All content held back in buffer — skip this chunk
                                first_chunk = False
                                continue

                    response_letta_messages.append(chunk)  # the run's record: what the caller gets
                    yield f"data: {chunk.model_dump_json()}\n\n"
                    first_chunk = False

                # Check if step was cancelled - break out of the step loop
                if not self.should_continue and self.stop_reason.stop_reason == StopReasonType.cancelled.value:
                    if _canary_filter is not None:
                        _canary_filter.drop()
                    break

                # refresh in-context messages (TODO: remove?)
                # in_context_messages = await self._refresh_messages(in_context_messages)

                if not self.should_continue:
                    break

                # Fire credit check to run in parallel with loop overhead / next step setup
                credit_task = safe_create_task_with_return(self._check_credits())

                if i == max_steps - 1 and self.stop_reason is None:
                    self.stop_reason = self._no_step_is_left()

            # Security: flush the streaming canary filter. The text itself is out
            # already, with its step. If a canary was detected, the security
            # warning follows as the end of the last text. Otherwise nothing is
            # emitted. The stored response is handled separately by
            # apply_output_filters below.
            if _canary_filter is not None:
                flush_tail = _canary_filter.flush()
                await self._note_a_garbled_canary(_canary_filter, run_id)
                if flush_tail and _the_last_piece is not None:
                    flush_chunk = _the_last_piece.model_copy(update={"content": flush_tail})
                    response_letta_messages.append(flush_chunk)
                    yield f"data: {flush_chunk.model_dump_json()}\n\n"

            # Empty-step notice (v0.16.27): if the turn ended empty after the
            # bounded continuation nudge, _handle_ai_response set the pending
            # notice marker. Stream it as a synthesized final assistant chunk
            # (same construction as the canary-flush chunk above) so
            # token-streaming clients get something instead of silent nothing.
            # Non-token streaming and non-streaming paths already surface the
            # notice via the non-user filter / response body. Marker is
            # consumed here — cleared whether or not the yield happens.
            if self._pending_notice_text is not None:
                from letta.helpers.datetime_helpers import get_utc_time as _now
                from letta.schemas.letta_message import AssistantMessage as _NoticeMsg

                notice_chunk = _NoticeMsg(
                    id=f"message-{uuid.uuid4()}",
                    content=self._pending_notice_text,
                    date=_now(),
                    step_id=self._pending_notice_step_id,
                )
                self._pending_notice_text = None
                self._pending_notice_step_id = None
                yield f"data: {notice_chunk.model_dump_json()}\n\n"

            ## Rebuild context window after stepping (safety net)
            # if not self.agent_state.message_buffer_autoclear:
            #    if self.context_token_estimate is not None:
            #        await self.summarize_conversation_history(
            #            in_context_messages=in_context_messages,
            #            new_letta_messages=self.response_messages,
            #            total_tokens=self.context_token_estimate,
            #            force=False,
            #        )
            #    else:
            #        self.logger.warning(
            #            "Post-loop summarization skipped: last_step_usage is None. "
            #            "No step completed successfully or usage stats were not updated."
            #        )

            if self.stop_reason is None:
                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.end_turn.value)

            # Security: log message_sent when the agent responds to the user
            # (end_turn means the agent produced text output instead of a tool call)
            if self.stop_reason.stop_reason == StopReasonType.end_turn.value:
                await _ah_audit.log_message_sent(self.audit_logger, self.agent_id, self.actor, None, run_id, attribution=self.attribution)

        except (GeneratorExit, asyncio.CancelledError):
            # the caller has left: what it has read is looked through all the same
            if _canary_filter is not None:
                _canary_filter.flush()
                await asyncio.shield(self._note_a_garbled_canary(_canary_filter, run_id))
            raise
        except Exception as e:
            if _canary_filter is not None:
                _canary_filter.flush()  # nothing of it goes out: the answer broke off
                await self._note_a_garbled_canary(_canary_filter, run_id)
            # Use repr() if str() is empty (happens with Exception() with no args)
            error_detail = str(e) or repr(e)
            # the log carries the error TYPE, not the message: the
            # message can carry the model's output
            self.logger.warning(f"Error during the agent stream ({type(e).__name__})")

            # Set stop_reason if not already set
            if self.stop_reason is None:
                # Classify error type
                if isinstance(e, SystemPromptTokenExceededError):
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.context_window_overflow_in_system_prompt.value)
                elif isinstance(e, LLMError):
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.llm_api_error.value)
                else:
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.error.value)

            if first_chunk or isinstance(e, (LLMError, SystemPromptTokenExceededError)):
                # Raise if no chunks sent yet (response not started, can return error status code).
                # The caller of this method names an error of the model: with the same
                # name, whether the answer had begun or not.
                await llm_adapter.aclose()
                raise
            else:
                yield f"data: {self.stop_reason.model_dump_json()}\n\n"

                # Mid-stream error: yield error event to client in SSE format
                error_message = LettaErrorMessage(
                    run_id=run_id,
                    error_type="internal_error",
                    message="An error occurred during agent execution.",
                    detail=error_detail,
                    error_code=(getattr(e, "details", None) or {}).get("error_code"),
                )
                yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"

                # Return immediately - don't fall through to finish chunks
                # This prevents sending end_turn finish chunks after an error
                await llm_adapter.aclose()
                return

        # Cleanup and finalize (only runs if no exception occurred)
        try:
            # Set context_tokens to expose actual context window usage (vs accumulated prompt_tokens)
            self.usage.context_tokens = self.context_token_estimate

            if run_id:
                # Filter out LettaStopReason from messages (only valid in LettaStreamingResponse, not LettaResponse)
                filtered_messages = [
                    m for m in response_letta_messages
                    if not isinstance(m, (LettaStopReason, SecurityFlagMessage))
                ]
                # v0.16.32: attach accumulated security flags to the final
                # assistant message in the job-metadata result too.
                if self._security_flags:
                    for _m in reversed(filtered_messages):
                        if getattr(_m, "message_type", None) == "assistant_message":
                            _m.security_flags = list(self._security_flags)
                            break
                result = LettaResponse(
                    messages=filtered_messages,
                    stop_reason=self.stop_reason,
                    usage=self.usage,
                    logprobs=self.logprobs,
                    turns=self.turns if self.return_token_ids and self.turns else None,
                    run_id=run_id,
                )
                # Security: apply output filters to the final response (same as non-streaming path).
                # This ensures persisted/audited messages are filtered even when the streaming
                # path was used. The rolling buffer filter above catches tokens mid-stream;
                # this catches any remaining canary in the stored message.
                result = await _outf.apply_output_filters(self, result)
                if self.job_update_metadata is None:
                    self.job_update_metadata = {}
                self.job_update_metadata["result"] = result.model_dump(mode="json")

            await self._request_checkpoint_finish(
                request_span=request_span, request_start_timestamp_ns=request_start_timestamp_ns, run_id=run_id
            )
            for finish_chunk in self.get_finish_chunks_for_stream(self.usage, self.stop_reason):
                yield f"data: {finish_chunk}\n\n"
        except Exception as cleanup_error:
            # Error during cleanup/finalization - ensure we still send a terminal event
            self.logger.error(f"Error during stream cleanup: {describe_error(cleanup_error)}", exc_info=True)

            # Set stop_reason if not already set
            if self.stop_reason is None:
                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.error.value)

            yield f"data: {self.stop_reason.model_dump_json()}\n\n"

            # Send error event
            error_message = LettaErrorMessage(
                run_id=run_id,
                error_type="cleanup_error",
                message="An error occurred during stream finalization.",
                detail=str(cleanup_error),
            )
            yield f"event: error\ndata: {error_message.model_dump_json()}\n\n"
            # Note: we don't send finish chunks here since we already errored
        finally:
            # Ensure adapter resources (e.g. WebSocket connections) are cleaned up
            await llm_adapter.aclose()

    async def _note_the_canary_in_the_answer(self, the_filter, run_id: Optional[str]) -> None:
        the_filter.mark_warning()
        await _ah_audit.log_canary_output_detected(
            self.audit_logger, self.agent_id, self.actor, None, run_id, attribution=self.attribution
        )

    async def _note_a_garbled_canary(self, the_filter, run_id: Optional[str]) -> None:
        """v0.16.37: found by flush() in the whole text. Only an event: the answer stays as it is."""
        if the_filter.skeleton_match is not None:
            await _ah_audit.log_canary_output_suspected(
                self.audit_logger, self.agent_id, self.actor, the_filter.skeleton_match, None, run_id, attribution=self.attribution
            )

    async def _check_for_system_prompt_overflow(self, system_message):
        """
        Since the system prompt cannot be compacted, we need to check to see if it is the cause of the context overflow
        """
        system_prompt_token_estimate = await count_tokens(
            actor=self.actor,
            llm_config=self.agent_state.llm_config,
            messages=[system_message],
        )
        if system_prompt_token_estimate is not None and system_prompt_token_estimate >= self.agent_state.llm_config.context_window:
            self.should_continue = False
            self.stop_reason = LettaStopReason(stop_reason=StopReasonType.context_window_overflow_in_system_prompt.value)
            raise SystemPromptTokenExceededError(
                system_prompt_token_estimate=system_prompt_token_estimate,
                context_window=self.agent_state.llm_config.context_window,
            )

    async def _checkpoint_messages(self, run_id: str, step_id: str, new_messages: list[Message], in_context_messages: list[Message]):
        """
        Checkpoint the current message state - run this only when the current messages are 'safe' - meaning the step has completed successfully.

        This handles:
        - Persisting the new messages into the `messages` table
        - Updating the in-memory trackers for in-context messages (`self.in_context_messages`) and agent state (`self.agent_state.message_ids`)
        - Updating the DB with the current in-context messages (`self.agent_state.message_ids`) OR conversation_messages table

        Args:
            run_id: The run ID to associate with the messages
            step_id: The step ID to associate with the messages
            new_messages: The new messages to persist
            in_context_messages: The current in-context messages
        """
        self._needs_its_lock()
        # make sure all the new messages have the correct run_id, step_id, and conversation_id
        for message in new_messages:
            message.step_id = step_id
            message.run_id = run_id
            message.conversation_id = self.conversation_id

        the_canary = getattr(getattr(self, "canary_checker", None), "canary_value", None)
        # persist the new message objects - ONLY place where messages are persisted
        await self.message_manager.create_many_messages_async(
            [without_the_canary(a_message, the_canary) for a_message in new_messages],
            actor=self.actor,
            run_id=run_id,
            project_id=self.agent_state.project_id,
            template_id=self.agent_state.template_id,
        )

        if self.conversation_id:
            # Conversation mode: update conversation_messages table
            # Add new messages to conversation tracking
            new_message_ids = [m.id for m in new_messages]
            if new_message_ids:
                await ConversationManager().add_messages_to_conversation(
                    conversation_id=self.conversation_id,
                    agent_id=self.agent_state.id,
                    message_ids=new_message_ids,
                    actor=self.actor,
                )

            # Update which messages are in context
            # Note: update_in_context_messages also updates positions to preserve order
            await ConversationManager().update_in_context_messages(
                conversation_id=self.conversation_id,
                in_context_message_ids=[m.id for m in in_context_messages],
                actor=self.actor,
            )
        else:
            # Default mode: update agent.message_ids
            await self.agent_manager.update_message_ids_async(
                agent_id=self.agent_state.id,
                message_ids=[m.id for m in in_context_messages],
                actor=self.actor,
            )
            self.agent_state.message_ids = [m.id for m in in_context_messages]  # update in-memory state

        self.in_context_messages = in_context_messages  # update in-memory state

    def _create_compaction_event_message(
        self,
        step_id: str | None,
        run_id: str | None,
        trigger: str,
    ) -> EventMessage:
        """
        Create an EventMessage to notify the client that compaction is starting.

        Args:
            step_id: The current step ID
            run_id: The current run ID
            trigger: The trigger that caused compaction (e.g., "context_window_exceeded", "post_step_context_check")

        Returns:
            EventMessage to yield before compaction starts
        """
        return EventMessage(
            id=str(uuid.uuid4()),
            date=get_utc_time(),
            event_type="compaction",
            event_data={
                "trigger": trigger,
                "context_token_estimate": self.context_token_estimate,
                "context_window": self.agent_state.llm_config.context_window,
            },
            run_id=run_id,
            step_id=step_id,
        )

    def _create_summary_result_message(
        self,
        summary_message: Message,
        summary_text: str,
        step_id: str | None,
        run_id: str | None,
        include_compaction_messages: bool,
    ) -> list[LettaMessage]:
        """
        Create the summary message to yield to the client after compaction completes.

        Args:
            summary_message: The persisted summary Message object
            summary_text: The raw summary text (unpacked)
            step_id: The current step ID
            run_id: The current run ID
            include_compaction_messages: If True, return SummaryMessage; if False, return UserMessage

        Returns:
            List of LettaMessage objects to yield to the client
        """
        if include_compaction_messages:
            # Extract compaction_stats from the packed message content if available
            compaction_stats = extract_compaction_stats_from_message(summary_message)

            # New behavior: structured SummaryMessage
            return [
                SummaryMessage(
                    id=summary_message.id,
                    date=summary_message.created_at,
                    summary=summary_text,
                    otid=Message.generate_otid_from_id(summary_message.id, 0),
                    step_id=step_id,
                    run_id=run_id,
                    compaction_stats=compaction_stats,
                ),
            ]
        else:
            # Old behavior: UserMessage with packed JSON
            messages = list(Message.to_letta_messages(summary_message))
            # Set otid on returned messages (summary Message doesn't have otid set at creation)
            for i, msg in enumerate(messages):
                if not msg.otid:
                    msg.otid = Message.generate_otid_from_id(summary_message.id, i)
            return messages

    async def _end_a_stopped_step(self, step_id, step_metrics, agent_step_span, logged_step) -> None:
        """The model's call was made and counts: the step keeps its tokens and its time, and says `cancelled`."""
        self.should_continue = False
        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
        await self._step_checkpoint_finish(step_metrics, agent_step_span, logged_step)
        if logged_step:
            await self.step_manager.update_step_cancelled_async(self.actor, step_id, self.stop_reason)

    @trace_method
    async def _step(
        self,
        messages: list[Message],  # current in-context messages
        llm_adapter: LettaLLMAdapter,
        input_messages_to_persist: list[Message] | None = None,
        run_id: str | None = None,
        # use_assistant_message: bool = True,
        include_return_message_types: list[MessageType] | None = None,
        request_start_timestamp_ns: int | None = None,
        remaining_turns: int = -1,
        dry_run: bool = False,
        enforce_run_id_set: bool = True,
        include_compaction_messages: bool = False,
        billing_context: Optional["BillingContext"] = None,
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
            include_return_message_types: Filter for which message types to yield
            request_start_timestamp_ns: Start time for tracking request duration
            remaining_turns: Number of turns remaining (for max_steps enforcement)
            dry_run: If true, only build and return the request without executing

        Yields:
            LettaMessage or dict: Chunks for streaming mode, or request data for dry_run
        """
        if enforce_run_id_set and run_id is None:
            raise AssertionError("run_id is required when enforce_run_id_set is True")

        input_messages_to_persist = input_messages_to_persist or []

        if self.context_token_estimate is None:
            self.logger.warning("Context token estimate is not set")

        compaction_trigger_threshold = get_compaction_trigger_threshold(self.agent_state.llm_config)
        the_tokens_that_stay = self.context_token_estimate or 0  # without the thinking that the next request can do without

        step_progression = StepProgression.START
        caught_exception = None
        # TODO(@caren): clean this up
        tool_calls, content, agent_step_span, _first_chunk, step_id, logged_step, _step_start_ns, step_metrics = (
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
            require_tool_call = self.tool_rules_solver.should_force_tool_call()

            if self._require_tool_call != require_tool_call:
                if require_tool_call:
                    self.logger.info("switching to constrained mode (forcing tool call)")
                else:
                    self.logger.info("switching to unconstrained mode (allowing non-tool responses)")
            self._require_tool_call = require_tool_call

            # v0.16.37: buffer for native-mode tool_call
            # chunks. They are held back during generation (see the invocation
            # loop) and released after _handle_ai_response, when the
            # policy/canary verdict is known. Defined unconditionally here so
            # the release point is safe on every path (approval-response steps
            # never fill it; cleared per retry attempt).
            _tool_call_chunks_buffer: list = []
            the_text_has_begun = False  # then the model isn't asked again: the caller would read two answers in one
            sorted_calls = SortedCalls()

            # Refresh messages at the start of each step to scrub inner thoughts.
            # NOTE: We skip system prompt refresh during normal steps to preserve prefix caching.
            # The system prompt is only rebuilt after compaction or message reset.
            try:
                messages = await self._refresh_messages(messages)
            except Exception as e:
                self.logger.warning(f"Failed to refresh messages at step start: {describe_error(e)}")

            approval_request, approval_response = _maybe_get_approval_messages(messages)
            tool_call_denials, tool_returns = [], []
            if approval_request and approval_response:
                # case of handling approval responses
                content = approval_request.content

                # v0.16.38: the pure extraction (approved calls, denials,
                # client-side returns) lives in _extract_approval_actions so it
                # can be unit-tested directly; everything below that touches
                # self state (malformed-response validation, step_id
                # resolution, checkpoints) stays in _step.
                tool_calls, tool_call_denials, tool_returns = _extract_approval_actions(
                    approval_request, approval_response, messages
                )

                # Validate that the approval response contains meaningful data
                # If all three lists are empty, this is a malformed approval response
                if not tool_calls and not tool_call_denials and not tool_returns:
                    self.logger.error(
                        f"Invalid approval response: message {approval_response.id} has approvals "
                        f"but no tool calls, denials, or returns were extracted. "
                        f"This likely indicates a corrupted or malformed approval payload."
                    )
                    self.should_continue = False
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.invalid_tool_call.value)
                    return

                step_id = approval_request.step_id
                if step_id is None:
                    # Old approval messages may not have step_id set - generate a new one
                    self.logger.warning(f"Approval request message {approval_request.id} has no step_id, generating new step_id")
                    step_id = generate_step_id()
                    step_progression, logged_step, step_metrics, agent_step_span = await self._step_checkpoint_start(
                        step_id=step_id, run_id=run_id
                    )
                else:
                    step_metrics = await self.step_manager.get_step_metrics_async(step_id=step_id, actor=self.actor)
                # v0.16.38 rig catch): the approval-response path makes no
                # LLM call, so the auto-mode resolution in the else branch never
                # runs — but _handle_ai_response reads active_llm_config
                # unconditionally. Without this assignment every V3 approval
                # step died with UnboundLocalError before executing anything
                # (shipped broken in v0.16.37: the approval wiring was only ever
                # covered by source-shape guards, never driven end-to-end).
                active_llm_config = self.agent_state.llm_config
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

                # Auto mode: resolve handle to actual model config
                auto_mode_handle = self.agent_state.llm_config.handle
                is_auto_mode = auto_mode_handle in AUTO_MODE_HANDLES
                is_primary = False
                primary_handle = ""

                if is_auto_mode:
                    resolved_llm_config = None
                    try:
                        routing_client = await get_llm_routing_client()
                        active_llm_config, is_primary, primary_handle = await routing_client.resolve_auto_mode_config(
                            stored_llm_config=self.agent_state.llm_config,
                            actor=self.actor,
                        )
                        resolved_llm_config = active_llm_config
                        if not is_primary:
                            self.logger.info(f"[LLM ROUTER]: primary {primary_handle} rerouted, falling back to {active_llm_config.handle}")
                        # Content-based rerouting (e.g. images → vision-capable model)
                        active_llm_config = routing_client.apply_reroute_rules(
                            resolved_config=active_llm_config,
                            messages=messages,
                            stored_llm_config=self.agent_state.llm_config,
                            agent_state=self.agent_state,
                        )
                        resolved_llm_config = active_llm_config
                        active_llm_client = LLMClient.create(
                            provider_type=active_llm_config.model_endpoint_type,
                            put_inner_thoughts_first=True,
                            actor=self.actor,
                        )
                        # Update the adapter to use the resolved client and config
                        llm_adapter.llm_client = active_llm_client
                        llm_adapter.llm_config = active_llm_config
                    finally:
                        # Update persisted step with resolved model info so billing can
                        # identify the actual model and charge at the correct rate,
                        # even if resolution fails partway through.
                        if resolved_llm_config is not None:
                            await self.step_manager.update_step_resolved_model_async(
                                actor=self.actor,
                                step_id=step_id,
                                provider_name=resolved_llm_config.model_endpoint_type,
                                provider_category=resolved_llm_config.provider_category or "base",
                                model=resolved_llm_config.model,
                                model_endpoint=resolved_llm_config.model_endpoint,
                            )
                else:
                    active_llm_config = self.agent_state.llm_config
                    active_llm_client = self.llm_client

                # Prompt-based tool calling mode: for models that don't support
                # native tool calling, tools are embedded in the system prompt
                # and the text output is parsed as a tool call JSON.
                # Resolve "auto" mode once per agent loop step using async probe.
                if active_llm_config.resolved_tool_calling_mode is None:
                    from letta.llm_api.tool_capability_probe import resolve_tool_calling_mode_async

                    await resolve_tool_calling_mode_async(active_llm_config)

                # Set valid_tool_names for prompt-based tool calling fallback
                active_llm_config.valid_tool_names = {tool["name"] for tool in valid_tools}

                effective_tool_calling_mode = active_llm_config.resolved_tool_calling_mode or "native"
                if effective_tool_calling_mode == "prompt":
                    self.logger.info(
                        f"Prompt-based tool calling active for {active_llm_config.model}. "
                        f"Tools will be embedded in the system prompt and parsed from text output."
                    )

                force_tool_call = valid_tools[0]["name"] if len(valid_tools) == 1 and self._require_tool_call else None
                for llm_request_attempt in range(summarizer_settings.max_summarizer_retries + 1):
                    try:
                        _tool_call_chunks_buffer.clear()
                        request_system_prompt = self.generate_request_system_prompt(
                            client_skills=self.client_skills,
                            current_system_message=messages[0],
                        )
                        the_messages_to_send = self._the_unreadable_pair.added_to(messages) if self._the_unreadable_pair else messages
                        request_data = await active_llm_client.prepare_request_data(
                            agent_type=self.agent_state.agent_type,
                            messages=the_messages_to_send,
                            llm_config=active_llm_config,
                            tools=valid_tools,
                            force_tool_call=force_tool_call,
                            requires_subsequent_tool_call=self._require_tool_call,
                            tool_return_truncation_chars=self._compute_tool_return_truncation_chars(),
                            system=request_system_prompt,
                            without_thinking=self._the_thinking_is_too_long,
                        )
                        # TODO: Extend to more providers, and also approval tool rules
                        # TODO: this entire code block should be inside of the clients
                        # Enable parallel tool use when no tool rules are attached
                        try:
                            no_tool_rules = (
                                not self.agent_state.tool_rules
                                or len([t for t in self.agent_state.tool_rules if t.type != "requires_approval"]) == 0
                            )

                            # Anthropic/Bedrock/MiniMax parallel tool use (MiniMax uses Anthropic-compatible API)
                            if active_llm_config.model_endpoint_type in ["anthropic", "bedrock", "minimax"]:
                                if (
                                    isinstance(request_data.get("tool_choice"), dict)
                                    and "disable_parallel_tool_use" in request_data["tool_choice"]
                                ):
                                    # Gate parallel tool use on both: no tool rules and toggled on
                                    if no_tool_rules and active_llm_config.parallel_tool_calls:
                                        request_data["tool_choice"]["disable_parallel_tool_use"] = False
                                    else:
                                        # Explicitly disable when tool rules present or llm_config toggled off
                                        request_data["tool_choice"]["disable_parallel_tool_use"] = True

                            # OpenAI parallel tool use
                            elif active_llm_config.model_endpoint_type == "openai":
                                # For OpenAI, we control parallel tool calling via parallel_tool_calls field
                                # Only allow parallel tool calls when no tool rules and enabled in config
                                if "parallel_tool_calls" in request_data:
                                    if no_tool_rules and active_llm_config.parallel_tool_calls:
                                        request_data["parallel_tool_calls"] = True
                                    else:
                                        request_data["parallel_tool_calls"] = False

                            # Gemini (Google AI/Vertex) parallel tool use
                            elif active_llm_config.model_endpoint_type in ["google_ai", "google_vertex"]:
                                # Gemini supports parallel tool calling natively through multiple parts in the response
                                # We just need to ensure the config flag is set for tracking purposes
                                # The actual handling happens in GoogleVertexClient.convert_response_to_chat_completion
                                pass  # No specific request_data field needed for Gemini
                        except Exception:
                            # if this fails, we simply don't enable parallel tool use
                            pass
                        if dry_run:
                            yield request_data
                            return

                        # OTel: context composed after request data built
                        _sri.record_context_composed(self, messages=messages, valid_tools=valid_tools)

                        step_progression, step_metrics = self._step_checkpoint_llm_request_start(step_metrics, agent_step_span)

                        invocation = llm_adapter.invoke_llm(
                            request_data=request_data,
                            messages=the_messages_to_send,
                            tools=valid_tools,
                            use_assistant_message=False,  # NOTE: set to false
                            requires_approval_tools=self.tool_rules_solver.get_requires_approval_tools(
                                set([t["name"] for t in valid_tools])
                            )
                            + [ct.name for ct in self.client_tools],
                            step_id=step_id,
                            actor=self.actor,
                        )
                        async for chunk in invocation:
                            if isinstance(chunk, LettaStopReason):
                                continue  # an error follows, and it brings its own stop reason
                            if llm_adapter.supports_token_streaming():
                                if include_return_message_types is None or chunk.message_type in include_return_message_types:
                                    # v0.16.37: native-mode
                                    # tool_call chunks are BUFFERED, not yielded.
                                    # The policy/canary check runs at execution
                                    # time (after generation) — yielding raw
                                    # args as they arrive would put the exact
                                    # canary on the wire before the call is
                                    # blocked. Buffer now; _handle_ai_response
                                    # decides; the release point after it
                                    # yields redacted-or-clean chunks. Same
                                    # holdback pattern as the v0.16.26
                                    # prompt-mode fix. TTFT cost applies only
                                    # to tool-call chunks — text/reasoning
                                    # deltas still stream live.
                                    if (
                                        isinstance(chunk, LettaMessage)
                                        and chunk.message_type in (MessageType.tool_call_message, MessageType.approval_request_message)
                                    ):
                                        _tool_call_chunks_buffer.append(chunk)
                                    else:
                                        the_text_has_begun |= chunk.message_type == MessageType.assistant_message
                                        yield chunk
                        # Report success to circuit breaker (only for models with fallback routes)
                        routing_client = await get_llm_routing_client()
                        if routing_client.get_fallback_handle(active_llm_config.handle):
                            await routing_client.record_success(active_llm_config.handle)
                        # If you've reached this point without an error, break out of retry loop
                        break
                    except LLMRequestStoppedError:
                        raise
                    except ValueError as e:
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.invalid_llm_response.value)
                        raise e
                    except LLMEmptyResponseError as e:
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.invalid_llm_response.value)
                        raise e
                    except (LLMRateLimitError, LLMServerError, LLMProviderOverloaded) as e:
                        # Check if there's a fallback route for the current model
                        routing_client = await get_llm_routing_client()
                        current_handle = active_llm_config.handle
                        fallback_handle = routing_client.get_fallback_handle(current_handle)

                        if fallback_handle and not the_text_has_begun:
                            await routing_client.record_failure(current_handle)

                            fallback_config = await routing_client.get_fallback_config_for_handle(
                                fallback_handle=fallback_handle,
                                stored_llm_config=self.agent_state.llm_config,
                                actor=self.actor,
                            )
                            self.logger.warning(
                                f"[LLM ROUTER]: {current_handle} failed ({type(e).__name__}), falling back to {fallback_config.handle}"
                            )

                            # Switch to fallback for this attempt and any subsequent retries (e.g. compaction)
                            active_llm_config = fallback_config
                            active_llm_client = LLMClient.create(
                                provider_type=fallback_config.model_endpoint_type,
                                put_inner_thoughts_first=True,
                                actor=self.actor,
                            )
                            llm_adapter.llm_client = active_llm_client
                            llm_adapter.llm_config = active_llm_config
                            is_primary = False
                            continue
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.llm_api_error.value)
                        raise e
                    except LLMError as e:
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.llm_api_error.value)
                        # Circuit breaker: track consecutive LLM errors
                        action = _ah.record_circuit_breaker_error(self, "llm_api_error")
                        if action == "auto_compact" and not the_text_has_begun:
                            self.logger.warning(
                                "Circuit breaker triggered for llm_api_error (%d consecutive), force-clearing context",
                                _ah.get_circuit_breaker_counts(self).get("llm_api_error", 0),
                            )
                            # Force compact and retry instead of raising
                            try:
                                _msgs_before_cb = len(messages)
                                summary_message, messages, summary_text = await self.compact(
                                    messages,
                                    trigger_threshold=compaction_trigger_threshold,
                                    agent_step_span=agent_step_span,
                                    step_id=step_id,
                                    run_id=run_id,
                                    use_summary_role=include_compaction_messages,  # was an undefined name
                                    trigger="circuit_breaker_llm_error",
                                    context_tokens_before=self.context_token_estimate,
                                    messages_count_before=_msgs_before_cb,
                                    billing_context=billing_context,
                                )
                                # stopped while the summary was written: a new turn may have begun, so nothing is stored
                                if run_id and await self._check_run_cancellation(run_id):
                                    self.should_continue = False
                                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
                                    return
                                # OTel: compaction completed (circuit breaker path)
                                _sri.record_compaction_completed(self, trigger="circuit_breaker_llm_error", messages_before=_msgs_before_cb, messages_after=len(messages), tokens_before=self.context_token_estimate, tokens_after=self.context_token_estimate)
                            except LLMRequestStoppedError:
                                raise
                            except Exception:
                                self.logger.error("Circuit breaker auto-compact failed, raising original error")
                                raise e
                            continue  # retry with compacted context
                        raise e
                    except Exception as e:
                        if isinstance(e, ContextWindowExceededError) and not the_text_has_begun and llm_request_attempt < summarizer_settings.max_summarizer_retries:
                            # stopped meanwhile: no summary and no second try
                            if run_id and await self._check_run_cancellation(run_id):
                                self.should_continue = False
                                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
                                return
                            if carries_thinking(request_data):  # it goes before a summary is made
                                self._the_thinking_is_too_long = True
                                continue
                            # Retry case
                            self.logger.info(
                                f"Context window exceeded (error {describe_error(e)}), trying to compact messages attempt {llm_request_attempt + 1} of {summarizer_settings.max_summarizer_retries + 1}"
                            )
                            try:
                                # Capture pre-compaction state for metadata
                                context_tokens_before = self.context_token_estimate
                                messages_count_before = len(messages)

                                # Yield event notification before compaction starts
                                if include_compaction_messages:
                                    yield self._create_compaction_event_message(
                                        step_id=step_id,
                                        run_id=run_id,
                                        trigger="context_window_exceeded",
                                    )

                                # Ensure system prompt is recompiled before summarization so compaction
                                # operates on the latest system+memory state (including recent repairs).
                                # NOTE: we no longer refresh the system prompt before compaction so we can leverage cache for self mode
                                # messages = await self._refresh_messages(messages, force_system_prompt_refresh=True)

                                summary_message, messages, summary_text = await self.compact(
                                    messages,
                                    trigger_threshold=compaction_trigger_threshold,
                                    run_id=run_id,
                                    step_id=step_id,
                                    use_summary_role=include_compaction_messages,
                                    trigger="context_window_exceeded",
                                    context_tokens_before=context_tokens_before,
                                    messages_count_before=messages_count_before,
                                    billing_context=billing_context,
                                )
                                # stopped while the summary was written: a new turn may have begun, so nothing is stored
                                if run_id and await self._check_run_cancellation(run_id):
                                    self.should_continue = False
                                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
                                    return
                                # OTel: compaction completed (context window exceeded path)
                                _sri.record_compaction_completed(self, trigger="context_window_exceeded", messages_before=messages_count_before, messages_after=len(messages), tokens_before=context_tokens_before, tokens_after=self.context_token_estimate)

                                # Recompile the persisted system prompt after compaction so subsequent
                                # turns load the repaired system+memory state from message_ids[0].
                                await self.agent_manager.rebuild_system_prompt_async(
                                    agent_id=self.agent_state.id,
                                    actor=self.actor,
                                    force=True,
                                    update_timestamp=True,
                                )
                                # Force system prompt rebuild after compaction to update memory blocks and timestamps
                                messages = await self._refresh_messages(messages, force_system_prompt_refresh=True)
                                self.logger.info("Summarization succeeded, continuing to retry LLM request")

                                # Persist the summary message
                                self.response_messages.append(summary_message)
                                await self._checkpoint_messages(
                                    run_id=run_id,
                                    step_id=step_id,
                                    new_messages=[summary_message],
                                    in_context_messages=messages,
                                )

                                # Yield summary result message to client
                                for msg in self._create_summary_result_message(
                                    summary_message=summary_message,
                                    summary_text=summary_text,
                                    step_id=step_id,
                                    run_id=run_id,
                                    include_compaction_messages=include_compaction_messages,
                                ):
                                    yield msg

                                continue
                            except SystemPromptTokenExceededError:
                                self.should_continue = False
                                self.stop_reason = LettaStopReason(
                                    stop_reason=StopReasonType.context_window_overflow_in_system_prompt.value
                                )
                                raise
                            except Exception as e:
                                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.error.value)
                                self.logger.error(f"Unknown error during the summarization run {run_id} ({type(e).__name__})")
                                raise e

                        else:
                            self.stop_reason = LettaStopReason(stop_reason=StopReasonType.error.value)
                            self.logger.error(f"Unknown error during the run {run_id} ({type(e).__name__})")
                            raise e

                step_progression, step_metrics = self._step_checkpoint_llm_request_finish(
                    step_metrics, agent_step_span, llm_adapter.llm_request_finish_timestamp_ns
                )
                # update metrics
                await self._update_global_usage_stats(llm_adapter.usage)

                # OTel: LLM response processed (after usage stats updated for per-step tokens)
                _sri.record_llm_response(self, reasoning_content=content, model_name=active_llm_config.model)

                # Use prompt_tokens for context estimate (not total_tokens) —
                # prompt_tokens is the context window size, completion_tokens are already done.
                if llm_adapter.usage and llm_adapter.usage.prompt_tokens is not None and llm_adapter.usage.prompt_tokens > 0:
                    self.context_token_estimate = llm_adapter.usage.prompt_tokens
                else:
                    self.context_token_estimate = llm_adapter.usage.total_tokens
                self.logger.info(f"Context token estimate after LLM request: {self.context_token_estimate}")
                the_tokens_that_stay = what_must_stay(active_llm_config, request_data, self.context_token_estimate) or 0

                # Extract logprobs if present (for RL training)
                if llm_adapter.logprobs is not None:
                    self.logprobs = llm_adapter.logprobs

                # Track turn data for multi-turn RL training (SGLang native mode)
                if self.return_token_ids and hasattr(llm_adapter, "output_ids") and llm_adapter.output_ids:
                    self.turns.append(
                        TurnTokenData(
                            role="assistant",
                            output_ids=llm_adapter.output_ids,
                            output_token_logprobs=llm_adapter.output_token_logprobs,
                            content=llm_adapter.chat_completions_response.choices[0].message.content
                            if llm_adapter.chat_completions_response
                            else None,
                        )
                    )

                # Handle the AI response with the extracted data (supports multiple tool calls)
                # Gather tool calls - check for multi-call API first, then fall back to single
                if hasattr(llm_adapter, "tool_calls") and llm_adapter.tool_calls:
                    tool_calls = llm_adapter.tool_calls
                elif llm_adapter.tool_call is not None:
                    tool_calls = [llm_adapter.tool_call]
                else:
                    tool_calls = []

                # Enforce parallel_tool_calls=false by truncating to first tool call
                # Some providers (e.g. Gemini) don't respect this setting via API, so we enforce it client-side
                if len(tool_calls) > 1 and not active_llm_config.parallel_tool_calls:
                    self.logger.warning(
                        f"LLM returned {len(tool_calls)} tool calls but parallel_tool_calls=false. "
                        "Only the first one goes on."
                    )
                    tool_calls = [tool_calls[0]]

                # stopped while the model was writing: run no tool, store nothing
                if run_id and await self._check_run_cancellation(run_id):
                    await self._end_a_stopped_step(step_id, step_metrics, agent_step_span, logged_step)
                    step_progression = StepProgression.FINISHED
                    return

                # From here on there are only calls that the model finished and that can
                # be read. Everything below sees the same object: the checks, a person,
                # the caller, the tool and the conversation.
                sorted_calls = sort_the_calls(tool_calls, why_this_answer_was_cut_off(llm_adapter), self._all_tools())
                await log_the_refused_calls(self, sorted_calls, self._all_tools(), step_id, run_id)
                tool_calls = sorted_calls.good
                self._the_unreadable_pair = None  # the model has seen it

            # get the new generated `Message` objects from handling the LLM response
            # the ids the approval response actually APPROVED. Only
            # these get the tool-rule exemption in _handle_ai_response;
            # pending parallel passengers stay subject to the rules.
            _approved_ids: set[str] = set()
            if approval_response is not None and approval_response.approvals:
                _approved_ids, _ = _the_answers(approval_request, approval_response)
            if sorted_calls.refused and not tool_calls:
                new_messages = the_messages_without_the_calls(
                    self.agent_state, content or llm_adapter.content, llm_adapter.message_id, step_id, run_id
                )
                _tool_call_chunks_buffer.clear()  # the caller gets nothing of a refused call
                self.should_continue, self.stop_reason = True, None  # decided below
            else:
                new_messages, self.should_continue, self.stop_reason = await self._handle_ai_response(
                    tool_calls=tool_calls,
                    valid_tool_names=[tool["name"] for tool in valid_tools],
                    tool_rules_solver=self.tool_rules_solver,
                    usage=UsageStatistics(
                        completion_tokens=self.usage.completion_tokens,
                        prompt_tokens=self.usage.prompt_tokens,
                        total_tokens=self.usage.total_tokens,
                    ),
                    content=content or llm_adapter.content,
                    pre_computed_assistant_message_id=llm_adapter.message_id,
                    step_id=step_id,
                    initial_messages=[],  # input_messages_to_persist, # TODO: deprecate - super confusing
                    agent_step_span=agent_step_span,
                    is_final_step=(remaining_turns == 0),
                    run_id=run_id,
                    step_metrics=step_metrics,
                    is_approval_response=approval_response is not None,
                    tool_call_denials=tool_call_denials,
                    tool_returns=tool_returns,
                    finish_reason=llm_adapter.finish_reason,
                    active_llm_config=active_llm_config,
                    approved_tool_call_ids=_approved_ids,
                )
            if sorted_calls.refused:
                self._end_or_go_on_after(sorted_calls, new_messages)
            enforce_budget_override(self)

            # Stopped while a tool ran: the conversation is free since then, and what
            # this turn stores would take the place of a newer turn's messages. An
            # answer to an approval is stored: the conversation waits for it.
            if run_id and tool_calls and approval_response is None and await self._check_run_cancellation(run_id):
                await self._end_a_stopped_step(step_id, step_metrics, agent_step_span, logged_step)
                step_progression = StepProgression.FINISHED
                return

            self._give_the_pieces_their_new_ids(_tool_call_chunks_buffer)

            # A dropped call can have the id of a checked one: then the first piece
            # carries the checked call's arguments, and the later pieces none.
            for _an_id in {tc.id for tc in tool_calls} - set(self._filled_in_arguments):
                _checked_texts = [tc.function.arguments or "" for tc in tool_calls if tc.id == _an_id]
                _an_id = self._the_new_ids.get(_an_id, _an_id)
                if _an_id in self._filled_in_arguments:
                    continue
                _pieces = [getattr(c, "tool_call", None) for c in _tool_call_chunks_buffer]
                if "".join(_checked_texts) != "".join(p.arguments or "" for p in _pieces if getattr(p, "tool_call_id", None) == _an_id):
                    self._filled_in_arguments[_an_id] = _checked_texts[0]

            # v0.16.37: release the buffered native-mode
            # tool_call chunks. The policy/canary check has now run inside
            # _handle_ai_response — blocked call ids are known. Blocked calls'
            # args are replaced with the redaction marker (complete ToolCall)
            # or suppressed entirely (deltas of a blocked call); clean calls
            # release untouched, ordering preserved.
            for _tc_chunk in _tool_call_chunks_buffer:
                _released = self._redact_tool_call_chunk(_tc_chunk)
                if _released is not None:
                    yield _released
            # A call that the model wrote into its text comes whole: until the end, only
            # we know that it is one. It is as it is stored, without a blocked call's arguments.
            if tool_calls and getattr(getattr(llm_adapter, "interface", None), "wrote_its_call_as_text", False):
                for _a_message in Message.to_letta_messages_from_list(
                    [m for m in new_messages if m.role in ("assistant", "approval")], use_assistant_message=False, reverse=False
                ):
                    if _a_message.message_type in (MessageType.tool_call_message, MessageType.approval_request_message) and (
                        include_return_message_types is None or _a_message.message_type in include_return_message_types
                    ):
                        yield _a_message
            _tool_call_chunks_buffer.clear()

            # extend trackers with new messages
            self.response_messages.extend(new_messages)
            messages.extend(new_messages)

            # Track tool return turns for multi-turn RL training
            if self.return_token_ids:
                for msg in new_messages:
                    if msg.role == "tool":
                        # Get tool return content
                        tool_content = None
                        tool_name = None
                        if hasattr(msg, "tool_returns") and msg.tool_returns:
                            # Aggregate all tool returns into content (func_response is the actual content)
                            parts = []
                            for tr in msg.tool_returns:
                                if hasattr(tr, "func_response") and tr.func_response:
                                    if isinstance(tr.func_response, str):
                                        parts.append(tr.func_response)
                                    else:
                                        parts.append(str(tr.func_response))
                            tool_content = "\n".join(parts)
                        elif hasattr(msg, "content") and msg.content:
                            tool_content = msg.content if isinstance(msg.content, str) else str(msg.content)
                        if hasattr(msg, "name"):
                            tool_name = msg.name
                        if tool_content:
                            self.turns.append(
                                TurnTokenData(
                                    role="tool",
                                    content=tool_content,
                                    tool_name=tool_name,
                                )
                            )

            # step(...) has successfully completed! now we can persist messages and update the in-context messages + save metrics
            # persistence needs to happen before streaming to minimize chances of agent getting into an inconsistent state
            self._needs_its_lock()
            step_progression, step_metrics = await self._step_checkpoint_finish(step_metrics, agent_step_span, logged_step)
            await self._checkpoint_messages(
                run_id=run_id,
                step_id=step_id,
                new_messages=input_messages_to_persist + new_messages,
                in_context_messages=messages,  # update the in-context messages
            )

            # v0.16.32: emit security-flag events for THIS step before the
            # token/step branch point — covers both adapter modes (the teaching-app consumer
            # review finding 3). Detection already fired during execution
            # (flags accumulated at the validator call site above). Flows
            # through stream()'s loop like LettaStopReason (pydantic model,
            # out-of-band; excluded from LettaResponse builds).
            from letta.schemas.letta_message import SecurityFlagMessage

            for _flag in [f for f in self._security_flags if f.get("step_id") == step_id]:
                yield SecurityFlagMessage(
                    flag=_flag["flag"],
                    tool_name=_flag["tool_name"],
                    step_id=_flag.get("step_id"),
                    run_id=_flag.get("run_id"),
                )

            # yield back generated messages
            if llm_adapter.supports_token_streaming():
                if tool_calls:
                    # Stream each tool return if tools were executed
                    response_tool_returns = [msg for msg in new_messages if msg.role == "tool"]
                    for tr in response_tool_returns:
                        # Skip streaming for aggregated parallel tool returns (no per-call tool_call_id)
                        if tr.tool_call_id is None and tr.tool_returns:
                            continue
                        tool_return_letta = tr.to_letta_messages()[0]
                        if include_return_message_types is None or tool_return_letta.message_type in include_return_message_types:
                            yield tool_return_letta
            else:
                # TODO: modify this use step_response_messages
                filter_user_messages = [m for m in new_messages if m.role != "user"]
                letta_messages = Message.to_letta_messages_from_list(
                    filter_user_messages,
                    use_assistant_message=False,  # NOTE: set to false
                    reverse=False,
                    # text_is_assistant_message=(self.agent_state.agent_type == AgentType.react_agent),
                    text_is_assistant_message=True,
                )
                for message in letta_messages:
                    if include_return_message_types is None or message.message_type in include_return_message_types:
                        yield message

            yield THE_STEP_IS_STORED

            # check compaction
            if (
                self.context_token_estimate is not None
                and self.context_token_estimate > compaction_trigger_threshold
                and the_tokens_that_stay > compaction_trigger_threshold
                and not (run_id and await self._check_run_cancellation(run_id))
            ):
                self.logger.info(
                    "Compaction threshold exceeded "
                    f"(current: {self.context_token_estimate}, threshold: {compaction_trigger_threshold}, "
                    f"context_window: {self.agent_state.llm_config.context_window}), trying to compact messages"
                )

                # Capture pre-compaction state for metadata
                context_tokens_before = self.context_token_estimate
                messages_count_before = len(messages)

                # Yield event notification before compaction starts
                if include_compaction_messages:
                    yield self._create_compaction_event_message(
                        step_id=step_id,
                        run_id=run_id,
                        trigger="post_step_context_check",
                    )

                try:
                    # Ensure system prompt is recompiled before summarization so compaction
                    # operates on the latest system+memory state (including recent repairs).
                    # NOTE: we no longer refresh the system prompt before compaction so we can leverage cache for self mode
                    # messages = await self._refresh_messages(messages, force_system_prompt_refresh=True)

                    summary_message, messages, summary_text = await self.compact(
                        messages,
                        trigger_threshold=compaction_trigger_threshold,
                        run_id=run_id,
                        step_id=step_id,
                        use_summary_role=include_compaction_messages,
                        trigger="post_step_context_check",
                        context_tokens_before=context_tokens_before,
                        messages_count_before=messages_count_before,
                        billing_context=billing_context,
                    )
                    # stopped while the summary was written: a new turn may have begun, so nothing is stored
                    if run_id and await self._check_run_cancellation(run_id):
                        self.should_continue = False
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
                        return
                    # OTel: compaction completed (post-step context check path)
                    _sri.record_compaction_completed(self, trigger="post_step_context_check", messages_before=messages_count_before, messages_after=len(messages), tokens_before=context_tokens_before, tokens_after=self.context_token_estimate)

                    # the ratio stop fires only if the context is
                    # still above the limit AFTER the compaction attempt.
                    await self._maybe_stop_after_compaction()

                    # Recompile the persisted system prompt after compaction so subsequent
                    # turns load the repaired system+memory state from message_ids[0].
                    await self.agent_manager.rebuild_system_prompt_async(
                        agent_id=self.agent_state.id,
                        actor=self.actor,
                        force=True,
                        update_timestamp=True,
                    )
                    # Force system prompt rebuild after compaction to update memory blocks and timestamps
                    messages = await self._refresh_messages(messages, force_system_prompt_refresh=True)
                    # TODO: persist + return the summary message
                    # TODO: convert this to a SummaryMessage
                    self.response_messages.append(summary_message)

                    # Yield summary result message to client
                    for msg in self._create_summary_result_message(
                        summary_message=summary_message,
                        summary_text=summary_text,
                        step_id=step_id,
                        run_id=run_id,
                        include_compaction_messages=include_compaction_messages,
                    ):
                        yield msg

                    await self._checkpoint_messages(
                        run_id=run_id,
                        step_id=step_id,
                        new_messages=[summary_message],
                        in_context_messages=messages,
                    )
                except SystemPromptTokenExceededError:
                    self.should_continue = False
                    self.stop_reason = LettaStopReason(stop_reason=StopReasonType.context_window_overflow_in_system_prompt.value)
                    raise

        except LLMRequestStoppedError:
            if run_id:
                await self._check_run_cancellation(run_id)  # writes the event if the app was revoked
            if step_progression < StepProgression.FINISHED:
                await self._end_a_stopped_step(step_id, step_metrics, agent_step_span, logged_step)
                step_progression = StepProgression.FINISHED
            else:  # during the summary after the step
                self.should_continue = False
                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
            return
        except Exception as e:
            caught_exception = e
            # NOTE: message persistence does not happen in the case of an exception (rollback to previous state)
            # Use repr() if str() is empty (happens with Exception() with no args)
            error_detail = str(e) or repr(e)
            # the log carries the error TYPE, not the message. The
            # run's METADATA still carries the detail - that is a known
            # limit, and the notice says so.
            self.logger.warning(f"Error during step processing ({type(e).__name__})")
            self.job_update_metadata = {"error": error_detail}

            if the_limit := await _sec.the_runs_limit_behind(self, e):
                self.stop_reason = LettaStopReason(stop_reason=the_limit)

            # Stop the agent loop on any exception to prevent wasteful retry loops
            # (e.g., if post-step compaction fails, we don't want to keep retrying)
            self.should_continue = False
            # the log carries the exception's TYPE and the step it
            # stopped at - and NOT the exception's text, which is the
            # provider's or the client's own text. The text stays in
            # the steps table, where the operator can read it.
            self.logger.warning(
                f"Agent loop stopped due to exception (step_progression={step_progression.name}, "
                f"exception_type={type(e).__name__})"
            )

            # This indicates we failed after we decided to stop stepping, which indicates a bug with our flow.
            if not self.stop_reason:
                self.stop_reason = LettaStopReason(stop_reason=StopReasonType.error.value)
            elif self.stop_reason.stop_reason in (StopReasonType.end_turn, StopReasonType.max_steps, StopReasonType.tool_rule):
                self.logger.warning("Error occurred during step processing, with valid stop reason: %s", self.stop_reason.stop_reason)
            elif self.stop_reason.stop_reason not in (
                StopReasonType.no_tool_call,
                StopReasonType.invalid_tool_call,
                StopReasonType.invalid_llm_response,
                StopReasonType.llm_api_error,
                StopReasonType.context_window_overflow_in_system_prompt,
            ):
                self.logger.warning("Error occurred during step processing, with unexpected stop reason: %s", self.stop_reason.stop_reason)
            raise e
        finally:
            # always make sure we update the step/run metadata
            self.logger.debug("Running cleanup for agent loop run: %s", run_id)
            self.logger.info("Running final update. Step Progression: %s", step_progression)
            try:
                if step_progression == StepProgression.FINISHED:
                    if not self.should_continue:
                        if self.stop_reason is None:
                            self.stop_reason = LettaStopReason(stop_reason=StopReasonType.end_turn.value)
                        if logged_step and step_id:
                            await self.step_manager.update_step_stop_reason(self.actor, step_id, self.stop_reason.stop_reason)
                    if not self.stop_reason or self.stop_reason.stop_reason != StopReasonType.context_window_overflow_in_system_prompt:
                        # only return if the stop reason is not context window overflow in system prompt
                        return
                if step_progression < StepProgression.STEP_LOGGED:
                    # Error occurred before step was fully logged
                    import traceback

                    if logged_step and caught_exception is None and await self._run_is_cancelled(run_id):
                        # stopped: nobody reads on, or the request to the model was ended
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.cancelled.value)
                        await self.step_manager.update_step_cancelled_async(self.actor, step_id, self.stop_reason)
                    elif logged_step:
                        await self.step_manager.update_step_error_async(
                            actor=self.actor,
                            step_id=step_id,  # Use original step_id for telemetry
                            error_type=type(caught_exception).__name__ if caught_exception is not None else "Unknown",
                            error_message=str(caught_exception) if caught_exception is not None else "Unknown error",
                            error_traceback=traceback.format_exc(),
                            stop_reason=self.stop_reason,
                        )
                elif step_progression <= StepProgression.LOGGED_TRACE:
                    if self.stop_reason is None:
                        self.logger.warning("Error in step after logging step")
                        self.stop_reason = LettaStopReason(stop_reason=StopReasonType.error.value)
                    if logged_step:
                        await self.step_manager.update_step_stop_reason(self.actor, step_id, self.stop_reason.stop_reason)
                else:
                    self.logger.warning("Invalid StepProgression value")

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
                # Expected shape after an abandoned run: the client disconnected,
                # rows were never persisted (or already cleaned) — one clean line,
                # no traceback (the old WARNING-per-abandonment noise misled triage).
                self.logger.info(
                    f"Skipping post-completion step tracking: step/run rows absent (abandoned run?) run_id={run_id}"
                )
            except Exception as e:
                self.logger.warning(f"Error during post-completion step tracking: {describe_error(e)}")

    @trace_method
    async def _handle_ai_response(
        self,
        valid_tool_names: list[str],
        tool_rules_solver: ToolRulesSolver,
        usage: UsageStatistics,
        content: list[TextContent | ReasoningContent | RedactedReasoningContent | OmittedReasoningContent] | None = None,
        pre_computed_assistant_message_id: str | None = None,
        step_id: str | None = None,
        initial_messages: list[Message] | None = None,
        agent_step_span: Span | None = None,
        is_final_step: bool | None = None,
        run_id: str | None = None,
        step_metrics: StepMetrics = None,
        is_approval_response: bool | None = None,
        tool_calls: list[ToolCall] = [],
        tool_call_denials: list[ToolCallDenial] = [],
        tool_returns: list[ToolReturn] = [],
        finish_reason: str | None = None,
        active_llm_config: object = None,
        approved_tool_call_ids: set[str] | None = None,
    ) -> tuple[list[Message], bool, LettaStopReason | None]:
        """
        Handle the final AI response once streaming completes, execute / validate tool calls,
        decide whether we should keep stepping, and persist state.

        Unified approach: treats single and multi-tool calls uniformly to reduce code duplication.
        """

        # normalize — None means the EMPTY set, never
        # "exempt everything". A caller that forgets the argument gets the
        # fail-closed behavior (no call is approved).
        approved_tool_call_ids = approved_tool_call_ids or set()

        # v0.16.37: per-step blocked-call tracker. Populated by _run_one
        # (canary / policy deny) and the step-2 approval gate (canary-bearing
        # approval candidates); consumed by the streaming chunk holdback and
        # the storage-time args redaction below.
        self._security_blocked_tool_call_ids = set()
        # the calls whose arguments a tool rule filled in, for the pieces that wait
        self._filled_in_arguments: Dict[str, Optional[str]] = {}
        self._the_new_ids: Dict[str, str] = {}
        the_streamed_ids = [tc.id for tc in tool_calls]
        the_used_ids = {tc.id for a_message in self.in_context_messages for tc in a_message.tool_calls or []}
        tool_calls = _one_call_for_each_id(tool_calls, is_approval_response, the_used_ids)
        # the pieces that wait for the verdict still have the model's own id
        self._the_streamed_ids = {} if is_approval_response else {tc.id: an_id for tc, an_id in zip(tool_calls, the_streamed_ids)}

        # 1. Handle no-tool cases (content-only or no-op)
        if not tool_calls and not tool_call_denials and not tool_returns:
            # Case 1a: No tool call, no content (LLM no-op)
            if content is None or len(content) == 0:
                # Check if there are required-before-exit tools that haven't been called
                uncalled = tool_rules_solver.get_uncalled_required_tools(available_tools=set([t.name for t in self.agent_state.tools]))
                if uncalled:
                    heartbeat_reason = (
                        f"{NON_USER_MSG_PREFIX}ToolRuleViolated: You must call {', '.join(uncalled)} at least once to exit the loop."
                    )
                    from letta.server.rest_api.utils import create_heartbeat_system_message

                    heartbeat_msg = create_heartbeat_system_message(
                        agent_id=self.agent_state.id,
                        model=self.agent_state.llm_config.model,
                        function_call_success=True,
                        timezone=self.agent_state.timezone,
                        heartbeat_reason=heartbeat_reason,
                        run_id=run_id,
                    )
                    messages_to_persist = (initial_messages or []) + [heartbeat_msg]
                    continue_stepping, stop_reason = True, None
                else:
                    # Prompt-mode empty-step handling (v0.16.27): nemotron
                    # intermittently emits narration-only completions mid-task
                    # ("Now search for growth.") and stops — no content, no
                    # tool-call envelope in either channel. Ending silently
                    # here broke turns with only reasoning and nothing else
                    # (the teaching-app consumer's residual #2). In prompt mode, a reasoning-only
                    # MID-TURN completion is never a legitimate final answer
                    # (answers travel in content): nudge ONCE with a
                    # continuation heartbeat; if the model stops again, end
                    # with a visible notice — persisted AND streamed.
                    # Mode precedence per resolve_tool_calling_mode's contract
                    # (tool_capability_probe.py): pinned override wins FIRST,
                    # then the pre-resolved cache.
                    _mode = getattr(active_llm_config, "tool_calling_mode", None) or getattr(
                        active_llm_config, "resolved_tool_calling_mode", None
                    )
                    _mid_turn = any(getattr(m, "role", None) == "tool" for m in self.response_messages)
                    if _mode == "prompt" and _mid_turn and not self._empty_step_nudged:
                        self._empty_step_nudged = True
                        heartbeat_reason = (
                            f"{NON_USER_MSG_PREFIX}The previous step produced only reasoning with no "
                            f"tool call and no message. Continue the task: emit the tool call JSON or "
                            f"a final answer."
                        )
                        from letta.server.rest_api.utils import create_heartbeat_system_message

                        nudge_msg = create_heartbeat_system_message(
                            agent_id=self.agent_state.id,
                            model=self.agent_state.llm_config.model,
                            function_call_success=True,
                            timezone=self.agent_state.timezone,
                            heartbeat_reason=heartbeat_reason,
                            run_id=run_id,
                        )
                        messages_to_persist = (initial_messages or []) + [nudge_msg]
                        continue_stepping, stop_reason = True, None
                    elif _mode == "prompt" and _mid_turn:
                        # Already nudged once and still empty: visible notice.
                        self._pending_notice_text = EMPTY_RESPONSE_NOTICE
                        self._pending_notice_step_id = step_id
                        notice_msg = Message(
                            role=MessageRole.assistant,
                            content=[TextContent(text=EMPTY_RESPONSE_NOTICE)],
                            agent_id=self.agent_state.id,
                            model=self.agent_state.llm_config.model,
                            created_at=get_utc_time(),
                            run_id=run_id,
                            step_id=step_id,
                        )
                        messages_to_persist = (initial_messages or []) + [notice_msg]
                        continue_stepping, stop_reason = False, LettaStopReason(stop_reason=StopReasonType.end_turn.value)
                    else:
                        # No required tools remaining, end turn without persisting no-op
                        # (first-step reasoning-only, native mode, no tool history — unchanged)
                        continue_stepping = False
                        stop_reason = LettaStopReason(stop_reason=StopReasonType.end_turn.value)
                        messages_to_persist = initial_messages or []

            # Case 1b: No tool call but has content
            else:
                # Prompt-mode empty-step handling (v0.16.27), Case 1b variant:
                # the reasoning-only completion produces content=[ReasoningContent]
                # with NO TextContent — non-empty, so Case 1a's gate never fires,
                # and persisting it renders as a bare reasoning message: the same
                # silent death from the client's view. Same gate, same nudge,
                # same notice. Only fires when there is no user-visible text
                # (TextContent absent) — genuine final answers are untouched.
                _mode = getattr(active_llm_config, "tool_calling_mode", None) or getattr(
                    active_llm_config, "resolved_tool_calling_mode", None
                )
                _mid_turn = any(getattr(m, "role", None) == "tool" for m in self.response_messages)
                _has_text = any(isinstance(part, TextContent) for part in (content or []))
                if _mode == "prompt" and _mid_turn and not _has_text:
                    if not self._empty_step_nudged:
                        self._empty_step_nudged = True
                        heartbeat_reason = (
                            f"{NON_USER_MSG_PREFIX}The previous step produced only reasoning with no "
                            f"tool call and no message. Continue the task: emit the tool call JSON or "
                            f"a final answer."
                        )
                        from letta.server.rest_api.utils import create_heartbeat_system_message

                        nudge_msg = create_heartbeat_system_message(
                            agent_id=self.agent_state.id,
                            model=self.agent_state.llm_config.model,
                            function_call_success=True,
                            timezone=self.agent_state.timezone,
                            heartbeat_reason=heartbeat_reason,
                            run_id=run_id,
                        )
                        messages_to_persist = (initial_messages or []) + [nudge_msg]
                        return messages_to_persist, True, None
                    else:
                        # Already nudged once and still reasoning-only: visible notice.
                        self._pending_notice_text = EMPTY_RESPONSE_NOTICE
                        self._pending_notice_step_id = step_id
                        notice_msg = Message(
                            role=MessageRole.assistant,
                            content=[TextContent(text=EMPTY_RESPONSE_NOTICE)],
                            agent_id=self.agent_state.id,
                            model=self.agent_state.llm_config.model,
                            created_at=get_utc_time(),
                            run_id=run_id,
                            step_id=step_id,
                        )
                        messages_to_persist = (initial_messages or []) + [notice_msg]
                        return messages_to_persist, False, LettaStopReason(stop_reason=StopReasonType.end_turn.value)

                continue_stepping, heartbeat_reason, stop_reason = self._decide_continuation(
                    agent_state=self.agent_state,
                    tool_call_name=None,
                    tool_rule_violated=False,
                    tool_rules_solver=tool_rules_solver,
                    is_final_step=is_final_step,
                    finish_reason=finish_reason,
                )
                assistant_message = create_letta_messages_from_llm_response(
                    agent_id=self.agent_state.id,
                    model=self.agent_state.llm_config.model,
                    function_name=None,
                    function_arguments=None,
                    tool_execution_result=None,
                    tool_call_id=None,
                    function_response=None,
                    timezone=self.agent_state.timezone,
                    continue_stepping=continue_stepping,
                    heartbeat_reason=heartbeat_reason,
                    reasoning_content=content,
                    pre_computed_assistant_message_id=pre_computed_assistant_message_id,
                    step_id=step_id,
                    run_id=run_id,
                    is_approval_response=is_approval_response,
                    force_set_request_heartbeat=False,
                    add_heartbeat_on_continue=bool(heartbeat_reason),
                )
                messages_to_persist = (initial_messages or []) + assistant_message
            return messages_to_persist, continue_stepping, stop_reason

        # v0.16.37: policy check runs ONCE per tool call,
        # BEFORE the approval gate, for three reasons:
        #   (a) ordering — a canary-bearing call is excluded from the
        #       approval request (its args are never shown to a human) and
        #       blocked in _run_one instead;
        #   (b) policy require_approval joins the SAME approval request as
        #       tool-rule approvals (previously V3 treated policy
        #       REQUIRE_APPROVAL as flat DENY — dead approval machinery);
        #   (c) on approved calls, waive_approval=True lets deny rules below
        #       the approval rule still fire (approval waives ONLY the
        #       approval rule).
        # Decisions are stashed on the exec specs so _run_one does not
        # re-check (double audit events) — one check per call, ever.
        policy_decisions: Dict[str, Any] = {}
        # v0.16.41: canonicalize the arguments ONCE, BEFORE every
        # consumer — policy, canary, approval, execution. The executor used
        # to rewrite args after the checks (coerce_dict_args_by_annotations
        # JSON-decodes every string), so stringified/escaped values bypassed
        # every argument-level rule. The canonical dict is now the ONLY
        # form that flows downstream.
        canonical_args: Dict[str, Dict[str, Any]] = {}
        # (v0.16.44): ids whose canary audit already ran this step —
        # the loop checks every call below; the approval gate and _run_one
        # consult the blocked set and never double-log.
        _canary_audited_ids: set = set()
        _prefill_errors: Dict[str, str] = {}
        _unreadable_ids: set[str] = set()
        for tc in tool_calls:
            # A new call was read before it came here. A stored one that waited for a
            # person can be older than this check: it is refused, never run with `{}`.
            _raw_args = read_tool_call_arguments(tc.function.arguments, may_be_empty=takes_no_parameters(tc.function.name, self._all_tools()))
            if _raw_args is None:
                _unreadable_ids.add(tc.id)
                _raw_args = {}
            _tool_schema = None
            try:
                _t = next((t for t in self.agent_state.tools if t.name == tc.function.name), None)
                if _t is not None and _t.json_schema:
                    _tool_schema = _t.json_schema
            except Exception:
                _tool_schema = None
            canonical_args[tc.id] = canonicalize_tool_args(_raw_args, _tool_schema)
            # The arguments as the model wrote them: the canary check below
            # needs them, because a tool rule can replace the value that holds it.
            _model_args, _model_text = canonical_args[tc.id], tc.function.arguments
            # A tool rule can fill in arguments. They belong to the call from
            # here on, so that the policy checks, the person approves and the
            # conversation shows what will run. An approved call runs as it was
            # approved: the rules of this request don't know the call's turn.
            # A tool that the client brings itself is not the rule's tool.
            _is_the_clients = any(ct.name == tc.function.name for ct in self.client_tools or [])
            _prefill = None if is_approval_response or _is_the_clients else tool_rules_solver.last_prefilled_args_by_tool.get(tc.function.name)
            if _prefill and _t is not None and tc.id not in _unreadable_ids:
                try:
                    canonical_args[tc.id] = merge_and_validate_prefilled_args(tool=_t, llm_args=_model_args, prefilled_args=_prefill)
                    tc.function.arguments = json.dumps(canonical_args[tc.id], ensure_ascii=False)
                    if any(0xD800 <= ord(c) <= 0xDFFF for c in tc.function.arguments):
                        tc.function.arguments = json.dumps(canonical_args[tc.id])  # half an emoji can't be sent as it is
                    self._filled_in_arguments[tc.id] = tc.function.arguments
                except ValueError as ve:
                    _prefill_errors[tc.id] = str(ve)  # refused below
            # waive_approval applies ONLY to the
            # approved call ids. A pending parallel passenger never gets its
            # approval rule waived — nobody approved it. (Previously the
            # step-wide waiver exempted every call in an approval-response
            # step, including the passengers.)
            _tc_waive = bool(is_approval_response) and tc.id in (approved_tool_call_ids or set())
            policy_decisions[tc.id] = await _sec.check_policy(
                self, tc.function.name, canonical_args[tc.id], step_id, run_id,
                waive_approval=_tc_waive,
            )
            # (v0.16.44): the canary check runs for EVERY call at canonicalization —
            # before the approval gate, before the exec specs, before any
            # rejection path. The hit test is the canonical dict OR the raw
            # arguments string (a canary smuggled in malformed JSON has no
            # parsed form to scan). A hit registers the id as blocked and
            # audits once; every downstream rejection path returns the block
            # message and storage writes the marker.
            _canary_hit = self.canary_checker.check(_model_args) or self.canary_checker.check_text(_model_text)
            if _canary_hit:
                self._security_blocked_tool_call_ids.add(tc.id)
                _canary_audited_ids.add(tc.id)
                await _ah_audit.log_canary_detected(
                    self.audit_logger, self.agent_id, self.actor, tc.function.name, step_id, run_id,
                    attribution=self.attribution
                )

        # who approved or denied which call: the caller of THIS request
        if is_approval_response:
            for a_call, is_granted in [
                *((tc, True) for tc in tool_calls if tc.id in approved_tool_call_ids),
                *((a_denial, False) for a_denial in tool_call_denials),
            ]:
                await _ah_audit.log_tool_approval_answered(
                    self.audit_logger, self.agent_id, self.actor, a_call.function.name, a_call.id, is_granted, step_id, run_id,
                    attribution=self.attribution
                )

        # 2. Check whether tool call requires approval (includes client-side tools)
        if not is_approval_response:
            # Get names of client-side tools (these are executed by client, not server)
            client_tool_names = {ct.name for ct in self.client_tools} if self.client_tools else set()

            # Canary-bearing calls are NEVER approval candidates — they
            # flow to _run_one where the canary branch blocks them.
            # the canary check consumes the CANONICAL args (a canary
            # smuggled as a stringified value would otherwise be invisible
            # to the check while still decoded at execution).
            def _canary_bearing(tc) -> bool:
                # the loop already checked every call; consult the
                # blocked set instead of re-checking (and re-auditing).
                return tc.id in self._security_blocked_tool_call_ids

            # Tools requiring approval: requires_approval tools, client-side
            # tools, OR policy require_approval matches
            requested_tool_calls = [
                t
                for t in tool_calls
                if (
                    tool_rules_solver.is_requires_approval_tool(t.function.name)
                    or t.function.name in client_tool_names
                    or (
                        policy_decisions.get(t.id) is not None
                        and policy_decisions[t.id].action == "require_approval"
                    )
                )
                and not _canary_bearing(t)
                and t.id not in _prefill_errors
            ]
            allowed_tool_calls = [
                t
                for t in tool_calls
                if t.id in _prefill_errors
                or not (
                    tool_rules_solver.is_requires_approval_tool(t.function.name)
                    or t.function.name in client_tool_names
                    or (
                        policy_decisions.get(t.id) is not None
                        and policy_decisions[t.id].action == "require_approval"
                    )
                )
            ]
            # mixed case: canary-bearing approval candidates are excluded
            # from the approval request above. In the mixed-parallel case
            # (another call DOES need approval) the step returns here, so the
            # canary-bearing call would silently vanish — never blocked, never
            # audited. Block it explicitly instead: canary event + denial
            # return, args never shown to the human.
            _canary_blocked_approval_candidates = [
                t
                for t in tool_calls
                if (
                    tool_rules_solver.is_requires_approval_tool(t.function.name)
                    or t.function.name in client_tool_names
                    or (
                        policy_decisions.get(t.id) is not None
                        and policy_decisions[t.id].action == "require_approval"
                    )
                )
                and _canary_bearing(t)
            ]
            for _cb in _canary_blocked_approval_candidates:
                if _cb.id in _canary_audited_ids:
                    continue  # the loop already registered and audited it
                self._security_blocked_tool_call_ids.add(_cb.id)
                _canary_audited_ids.add(_cb.id)
                await _ah_audit.log_canary_detected(
                    self.audit_logger, self.agent_id, self.actor, _cb.function.name, step_id, run_id,
                    attribution=self.attribution
                )

            if requested_tool_calls:
                # (v0.16.44, the canary completion): an allowed call whose
                # id is already security-blocked (a canary hit registered
                # at canonicalization) must not ride into the approval
                # request with its raw arguments — the human would see the
                # canary. Its stored arguments are the redaction marker.
                # The refusal on approval comes through the APPROVAL-ID
                # VALIDATION, not this set: the approval-response step
                # validates the pending approval id against the registered
                # blocked ids (an approved id must be a live pending
                # approval), the canary check inside that validation
                # re-registers the hit, and _run_one refuses — it never
                # runs on approval.

                from letta.security.agent_security import BLOCKED_ARGS_REDACTION_MARKER

                _marker_allowed = []
                for _t in allowed_tool_calls:
                    if _t.id in self._security_blocked_tool_call_ids:
                        _t = _t.model_copy(deep=True)
                        _t.function.arguments = BLOCKED_ARGS_REDACTION_MARKER
                    _marker_allowed.append(_t)
                allowed_tool_calls = _marker_allowed
                approval_messages = create_approval_request_message_from_llm_response(
                    agent_id=self.agent_state.id,
                    model=self.agent_state.llm_config.model,
                    requested_tool_calls=requested_tool_calls,
                    allowed_tool_calls=allowed_tool_calls,
                    reasoning_content=content,
                    pre_computed_assistant_message_id=pre_computed_assistant_message_id,
                    step_id=step_id,
                    run_id=run_id,
                )
                for _t in requested_tool_calls:
                    _decision = policy_decisions.get(_t.id)
                    _by_policy = _decision is not None and _decision.action == "require_approval"
                    if not _by_policy and not tool_rules_solver.is_requires_approval_tool(_t.function.name):
                        continue  # a tool that the client runs: nobody is asked
                    await _ah_audit.log_tool_approval_requested(
                        self.audit_logger, self.agent_id, self.actor, _t.function.name,
                        (_decision.matched_rule or "policy default") if _by_policy else "the tool requires approval",
                        step_id, run_id, tool_call_id=_t.id, attribution=self.attribution
                    )
                messages_to_persist = (initial_messages or []) + approval_messages
                if _canary_blocked_approval_candidates:
                    messages_to_persist += create_tool_returns_for_denials(
                        tool_calls=[
                            ToolCallDenial(**t.model_dump(), reason="Tool call blocked: potential prompt exfiltration detected.")
                            for t in _canary_blocked_approval_candidates
                        ],
                        denial_reason="Tool call blocked: potential prompt exfiltration detected.",
                        timezone=self.agent_state.timezone,
                    )
                return messages_to_persist, False, LettaStopReason(stop_reason=StopReasonType.requires_approval.value)

        result_tool_returns = []

        # 3. Handle client side tool execution
        if tool_returns:
            # Clamp client-side tool returns before persisting (JSON-aware: truncate only the 'message' field)
            try:
                cap = self._compute_tool_return_truncation_chars()
            except Exception:
                cap = 5000

            for tr in tool_returns:
                try:
                    if tr.func_response and isinstance(tr.func_response, str):
                        parsed = json.loads(tr.func_response)
                        if isinstance(parsed, dict) and "message" in parsed and isinstance(parsed["message"], str):
                            msg = parsed["message"]
                            if len(msg) > cap:
                                original_len = len(msg)
                                parsed["message"] = msg[:cap] + f"... [truncated {original_len - cap} chars]"
                                tr.func_response = json.dumps(parsed)
                                self.logger.warning(f"Truncated client-side tool return message from {original_len} to {cap} chars")
                        else:
                            # Fallback to raw string truncation if not a dict with 'message'
                            if len(tr.func_response) > cap:
                                original_len = len(tr.func_response)
                                tr.func_response = tr.func_response[:cap] + f"... [truncated {original_len - cap} chars]"
                                self.logger.warning(f"Truncated client-side tool return (raw) from {original_len} to {cap} chars")
                except json.JSONDecodeError:
                    # Non-JSON or unexpected shape; truncate as raw string
                    if tr.func_response and len(tr.func_response) > cap:
                        original_len = len(tr.func_response)
                        tr.func_response = tr.func_response[:cap] + f"... [truncated {original_len - cap} chars]"
                        self.logger.warning(f"Truncated client-side tool return (non-JSON) from {original_len} to {cap} chars")
                except Exception as e:
                    # Unexpected error; log and skip truncation for this return
                    self.logger.warning(f"Failed to truncate client-side tool return: {describe_error(e)}")

            continue_stepping = True
            stop_reason = None
            result_tool_returns = tool_returns

        # 4. Handle denial cases
        if tool_call_denials:
            # Convert ToolCallDenial objects to ToolReturn objects using shared helper
            # Group denials by reason to potentially batch them, but for now process individually
            for tool_call_denial in tool_call_denials:
                denial_returns = create_tool_returns_for_denials(
                    tool_calls=[tool_call_denial],
                    denial_reason=tool_call_denial.reason,
                    timezone=self.agent_state.timezone,
                )
                result_tool_returns.extend(denial_returns)

        # 5. Unified tool execution path (works for both single and multiple tools)

        # 5. Unified tool execution path (works for both single and multiple tools)
        # Note: Parallel tool calling with tool rules is validated at agent create/update time.
        # At runtime, we trust that if tool_rules exist, parallel_tool_calls=false is enforced earlier.

        # 5a. Prepare execution specs for all tools
        exec_specs = []
        for tc in tool_calls:
            call_id = tc.id or f"call_{uuid.uuid4().hex[:8]}"
            name = tc.function.name
            raw_args_str = tc.function.arguments or ""
            # execution consumes the CANONICAL dict
            # — the exact form the policy checked. A missing entry is a BUG
            # (a path reached execution without canonicalization): reject
            # the call with a named error rather than re-parsing the raw
            # arguments — a raw re-parse is the bypass kept alive as
            # a fallback. Both entry paths (normal LLM step and
            # approval-resume) run through _handle_ai_response's
            # canonicalization loop above, so a miss cannot legitimately
            # happen.
            if tc.id not in canonical_args:
                exec_specs.append(
                    {
                        "id": call_id,
                        "name": name,
                        "args": {},
                        "raw_arguments": raw_args_str,
                        "violated": False,
                        "error": (
                            f"Internal security error: tool call {name} reached execution without "
                            "argument canonicalization (argument-canonicalization invariant violation). The call is rejected."
                        ),
                    }
                )
                self.logger.error(
                    f"argument-canonicalization invariant violation: tool call {name!r} ({tc.id}) reached the exec-spec "
                    "builder without a canonical_args entry — rejected."
                )
                continue
            args = dict(canonical_args[tc.id])
            args.pop(REQUEST_HEARTBEAT_PARAM, None)
            args.pop(INNER_THOUGHTS_KWARG, None)

            if tc.id in _unreadable_ids:
                exec_specs.append(
                    {
                        "id": call_id,
                        "name": name,
                        "args": dict(UNREADABLE_ARGUMENTS),
                        "raw_arguments": raw_args_str,
                        "violated": False,
                        "error": UNREADABLE_RESULT,
                    }
                )
                continue

            # on an approval-response step,
            # ONLY the approved call ids execute. Pending parallel calls
            # (_maybe_get_pending_tool_call_message) ride along unapproved —
            # previously they inherited the step-wide approval exemptions
            # (tool rules, policy waive, the step-2 gate). Any non-approved
            # call is rejected with a named error the model can retry
            # normally. None approved_tool_call_ids exempts NOTHING.
            if is_approval_response and call_id not in (approved_tool_call_ids or set()):
                exec_specs.append(
                    {
                        "id": call_id,
                        "name": name,
                        "args": {},
                        "violated": False,
                        "error": (
                            f"Tool call {name} was not part of the approved set and cannot execute in "
                            "this approval step. Resubmit it as a normal tool call."
                        ),
                    }
                )
                self.logger.warning(
                    f"Rejecting unapproved passenger tool call {name!r} ({call_id}) "
                    "on an approval-response step"
                )
                continue
            # Approved calls are exempt from the tool-rule check (the human
            # approved exactly this call; the rules gate re-entry, not the
            # approved execution).
            if is_approval_response:
                tool_rule_violated = False
            else:
                tool_rule_violated = name not in valid_tool_names

            # the rule's arguments were merged before the checks: only the refusal is left
            if not tool_rule_violated and tc.id in _prefill_errors:
                provenance = tool_rules_solver.last_prefilled_args_provenance.get(name)
                prov_suffix = f" (source={provenance})" if provenance else ""
                exec_specs.append(
                    {
                        "id": call_id,
                        "name": name,
                        "args": args,
                        "raw_arguments": raw_args_str,
                        "violated": False,
                        "error": f"Invalid prefilled tool arguments from tool rules{prov_suffix}: {_prefill_errors[tc.id]}",
                    }
                )
                continue

            exec_specs.append(
                {
                    "id": call_id,
                    "name": name,
                    "args": args,
                    "raw_arguments": raw_args_str,
                    "violated": tool_rule_violated,
                    "error": None,
                    # v0.16.37: policy decision stashed from the pre-approval
                    # gate check — one check per call, ever (no double audit).
                    "policy_decision": policy_decisions.get(tc.id),
                }
            )

        # 5c. Execute tools (sequentially for single, parallel for multiple)
        async def _run_one(spec: Dict[str, Any]):
            # (v0.16.44): the canary block comes FIRST — before the malformed and
            # rule-violation returns. A blocked id (registered at
            # canonicalization on the raw string or the canonical args) never
            # returns or persists raw args through any rejection path; the
            # storage redaction keys off the same set and writes the marker.
            if (
                spec.get("id") in self._security_blocked_tool_call_ids
                or self.canary_checker.check(spec.get("args") or {})
                or self.canary_checker.check_text(spec.get("raw_arguments") or "")
            ):
                _bid = spec.get("id")
                if _bid not in _canary_audited_ids:
                    _canary_audited_ids.add(_bid)
                    await _ah_audit.log_canary_detected(self.audit_logger, self.agent_id, self.actor, spec["name"], step_id, run_id, attribution=self.attribution)
                self._security_blocked_tool_call_ids.add(_bid)
                return ToolExecutionResult(
                    status="error",
                    func_return="Tool call blocked: potential prompt exfiltration detected.",
                ), 0
            if spec.get("error"):
                # Audit log: malformed tool call
                await _ah_audit.log_tool_denied(self.audit_logger, self.agent_id, self.actor, spec["name"], "malformed_arguments", step_id, run_id, attribution=self.attribution)
                return ToolExecutionResult(status="error", func_return=spec["error"]), 0
            if spec["violated"]:
                result = _build_rule_violation_result(spec["name"], valid_tool_names, tool_rules_solver)
                # Audit log: tool rule violation
                await _ah_audit.log_tool_denied(self.audit_logger, self.agent_id, self.actor, spec["name"], "tool_rule_violation", step_id, run_id, attribution=self.attribution)
                return result, 0
            # Security: policy decision comes stashed from the pre-approval gate
            # (v0.16.37) — the check already ran once per call.
            policy_decision = spec.get("policy_decision")
            if policy_decision is None:
                # Defensive fallback for specs built outside the normal loop
                # (e.g. retry specs): check now.
                # same scoping as the main loop —
                # waive only if this SPEC's call id is approved.
                policy_decision = await _sec.check_policy(
                    self, spec["name"], spec.get("args"), step_id, run_id,
                    waive_approval=bool(is_approval_response) and spec.get("id") in (approved_tool_call_ids or set()),
                )

            # Security: canary check on tool arguments — FIRST, before any
            # approval or denial handling (: a canary-bearing call must
            # never reach a human approval request; the step-2 gate already
            # excluded such calls, this is the enforcement point).
            if spec.get("id") in self._security_blocked_tool_call_ids or self.canary_checker.check(spec["args"]):
                # v0.16.37: the defensive fallback for specs built outside the normal loop
                # (the block above returns first for every audited call); kept so a
                # spec assembled outside the loop still blocks, logs and redacts.
                if spec.get("id") not in _canary_audited_ids:
                    self._security_blocked_tool_call_ids.add(spec["id"])
                    _canary_audited_ids.add(spec.get("id"))
                    await _ah_audit.log_canary_detected(self.audit_logger, self.agent_id, self.actor, spec["name"], step_id, run_id, attribution=self.attribution)
                return ToolExecutionResult(
                    status="error",
                    func_return="Tool call blocked: potential prompt exfiltration detected.",
                ), 0
            if not policy_decision.allowed:
                # Deny (policy REQUIRE_APPROVAL that somehow bypassed the
                # step-2 gate also lands here — fail-closed)
                self._security_blocked_tool_call_ids.add(spec["id"])
                await _ah_audit.log_tool_denied(self.audit_logger, self.agent_id, self.actor, spec["name"], policy_decision.reason, step_id, run_id, matched_rule=policy_decision.matched_rule, attribution=self.attribution)
                return ToolExecutionResult(
                    status="error",
                    func_return=f"Tool '{spec['name']}' is denied by the security policy. {policy_decision.reason}",
                ), 0
            # stopped since the answer was read: a call that hasn't started doesn't start
            is_over = getattr(self, "has_lost_its_lock", False)
            if is_over or (run_id and (is_approval_response or len(exec_specs) > 1) and await self._check_run_cancellation(run_id)):
                return ToolExecutionResult(status="error", func_return="Not run: the run was stopped."), 0
            t0 = get_utc_timestamp_ns()
            target_tool = next((x for x in self.agent_state.tools if x.name == spec["name"]), None)
            res = await self._execute_tool(
                target_tool=target_tool,
                tool_args=spec["args"],
                agent_state=self.agent_state,
                agent_step_span=agent_step_span,
                step_id=step_id,
            )
            # Security: validate tool output for prompt injection (opt-in, fail-open)
            if getattr(self, "tool_output_validation_enabled", False):
                from letta.security.tool_output_validator import validate_tool_output
                _tool_output_warning, _flag_label = await validate_tool_output(
                    spec["name"], str(res.func_return) if res.func_return else "", self,
                    step_id=step_id, run_id=run_id,
                )
                if _tool_output_warning:
                    _action = getattr(self, "tool_output_action", "warn")
                    if _action == "strip":
                        # v0.16.34: flagged content does NOT enter the model's
                        # context in raw form — whole return replaced (scanner
                        # emits labels, not spans). Minimal stub (ruling 3).
                        from letta.security.tool_output_validator import QUARANTINE_STUB

                        res.func_return = QUARANTINE_STUB
                    elif _action == "error":
                        from letta.security.tool_output_validator import QUARANTINE_ERROR

                        res.status = "error"
                        res.func_return = QUARANTINE_ERROR.format(label=_flag_label)
                    else:
                        # warn — today's behavior, byte-identical
                        res.func_return = (
                            (str(res.func_return) if res.func_return else "")
                            + _tool_output_warning
                        )
                    # v0.16.32 flag propagation: accumulate the signal (the
                    # single source — SSE event, message metadata, and run
                    # summary all derive from this list).
                    self._security_flags.append({
                        "flag": _flag_label,
                        "tool_name": spec["name"],
                        "step_id": step_id,
                        "run_id": run_id,
                    })
            # Security: append audit warning from policy engine (e.g., secret detected)
            if policy_decision.audit_warning:
                res.func_return = (
                    (str(res.func_return) if res.func_return else "")
                    + "\n\n[SECURITY WARNING] " + policy_decision.audit_warning
                )
            dt = get_utc_timestamp_ns() - t0
            # Audit log: tool executed (with category classification)
            await _ah_audit.log_tool_executed(self.audit_logger, self.agent_id, self.actor, spec["id"], spec["name"], step_id, run_id, attribution=self.attribution)
            # Record tool call for observability
            try:
                # Parse retrieval results for archival_memory_search (audit logging)
                _retrieval_results = None
                if spec["name"] == "archival_memory_search" and res.func_return:
                    from letta.observability.tool_call_recorder import _parse_retrieval_results
                    _retrieval_results = _parse_retrieval_results(res.func_return)
                await self.tool_call_recorder.record_tool_call(
                    step_id=step_id,
                    agent_id=self.agent_id,
                    organization_id=self.actor.organization_id if self.actor else None,
                    tool_name=spec["name"],
                    tool_args=spec["args"],
                    tool_result=str(res.func_return) if res.func_return else None,
                    duration_ns=dt,
                    success=res.success_flag,
                    retrieval_results=_retrieval_results,
                )
            except Exception as _rec_err:
                self.logger.warning(f"Failed to record tool call: {describe_error(_rec_err)}")
            return res, dt

        if len(exec_specs) == 1:
            results = [await _run_one(exec_specs[0])]
        else:
            # separate tools by parallel execution capability
            parallel_items = []
            serial_items = []

            for idx, spec in enumerate(exec_specs):
                target_tool = next((x for x in self.agent_state.tools if x.name == spec["name"]), None)
                if target_tool and target_tool.enable_parallel_execution:
                    parallel_items.append((idx, spec))
                else:
                    serial_items.append((idx, spec))

            # execute all parallel tools concurrently and all serial tools sequentially
            results = [None] * len(exec_specs)

            parallel_results = await asyncio.gather(*[_run_one(spec) for _, spec in parallel_items]) if parallel_items else []
            for (idx, _), result in zip(parallel_items, parallel_results):
                results[idx] = result

            for idx, spec in serial_items:
                results[idx] = await _run_one(spec)

        # 5d. Update metrics with execution time
        if step_metrics is not None and results:
            step_metrics.tool_execution_ns = max(dt for _, dt in results)

        # OTel: tool batch executed (single or parallel)
        _sri.record_tool_executed_batch(
            self,
            tool_names=[s["name"] for s in exec_specs],
            tool_results=[
                {"tool_name": s["name"], "success": results[i][0].success_flag, "duration_ns": results[i][1], "result_count": None}
                for i, s in enumerate(exec_specs)
            ],
            total_duration_ns=max(dt for _, dt in results) if results else None,
        )

        # 5e. Process results and compute function responses
        function_responses: list[Optional[str]] = []
        persisted_continue_flags: list[bool] = []
        persisted_stop_reasons: list[LettaStopReason | None] = []

        for idx, spec in enumerate(exec_specs):
            tool_execution_result, _ = results[idx]
            has_prefill_error = bool(spec.get("error"))

            # Validate and format function response
            truncate = spec["name"] not in {"conversation_search", "conversation_search_date", "archival_memory_search"}
            return_char_limit = next((t.return_char_limit for t in self.agent_state.tools if t.name == spec["name"]), None)
            function_response_string = validate_function_response(
                tool_execution_result.func_return,
                return_char_limit=return_char_limit,
                truncate=truncate,
            )
            function_responses.append(function_response_string)

            # Update last function response (for tool rules)
            self.last_function_response = package_function_response(
                was_success=tool_execution_result.success_flag,
                response_string=function_response_string,
                timezone=self.agent_state.timezone,
            )

            # Register successful tool call with solver
            if not spec["violated"] and not has_prefill_error:
                tool_rules_solver.register_tool_call(spec["name"])

            # Decide continuation for this tool
            if has_prefill_error:
                cont = False
                _hb_reason = None
                sr = LettaStopReason(stop_reason=StopReasonType.invalid_tool_call.value)
            else:
                cont, _hb_reason, sr = self._decide_continuation(
                    agent_state=self.agent_state,
                    tool_call_name=spec["name"],
                    tool_rule_violated=spec["violated"],
                    tool_rules_solver=tool_rules_solver,
                    is_final_step=(is_final_step and idx == len(exec_specs) - 1),
                    finish_reason=finish_reason,
                )
            persisted_continue_flags.append(cont)
            persisted_stop_reasons.append(sr)

        # 5f. Create messages using parallel message creation (works for both single and multi)
        # v0.16.37: storage-time redaction. Blocked calls'
        # args are redacted HERE — the single persist point — so every read
        # path (message list API, the orchestrator consumer's chat-history reload, future context)
        # sees the marker, never the canary. Raw args are not recoverable
        # client-readable anywhere, by design; forensics live in the security
        # event, not the message history.
        tool_call_specs = [
            {
                "name": s["name"],
                "arguments": (
                    # valid JSON string — the tool_use is replayed to the
                    # provider on the next request; non-JSON args 400 there
                    # (spec arguments are DICTS here — create_parallel_tool_
                    # messages json.dumps them — so parse the marker back to
                    # a dict or it gets double-encoded)
                    json.loads(_sec.BLOCKED_ARGS_REDACTION_MARKER)
                    if s["id"] in self._security_blocked_tool_call_ids
                    else s["args"]
                ),
                "id": s["id"],
            }
            for s in exec_specs
        ]
        tool_execution_results = [res for (res, _) in results]

        # Use the parallel message creation function for both single and multiple tools
        parallel_messages = create_parallel_tool_messages_from_llm_response(
            agent_id=self.agent_state.id,
            model=self.agent_state.llm_config.model,
            tool_call_specs=tool_call_specs,
            tool_execution_results=tool_execution_results,
            function_responses=function_responses,
            timezone=self.agent_state.timezone,
            run_id=run_id,
            step_id=step_id,
            reasoning_content=content,
            pre_computed_assistant_message_id=pre_computed_assistant_message_id,
            is_approval_response=is_approval_response,
            tool_returns=result_tool_returns,
        )

        messages_to_persist: list[Message] = (initial_messages or []) + parallel_messages

        # Set run_id and step_id on all messages before persisting
        for message in messages_to_persist:
            if message.run_id is None:
                message.run_id = run_id
            if message.step_id is None:
                message.step_id = step_id

        # 5g. Aggregate continuation decisions
        aggregate_continue = any(persisted_continue_flags) if persisted_continue_flags else False
        aggregate_continue = aggregate_continue or tool_call_denials or tool_returns

        # Determine aggregate stop reason
        aggregate_stop_reason = None
        for sr in persisted_stop_reasons:
            if sr is not None:
                aggregate_stop_reason = sr

        # For parallel tool calls, always continue to allow the agent to process/summarize results
        # unless a terminal tool was called or we hit max steps
        if len(exec_specs) > 1:
            has_terminal = any(sr and sr.stop_reason == StopReasonType.tool_rule.value for sr in persisted_stop_reasons)
            is_max_steps = any(sr and sr.stop_reason == StopReasonType.max_steps.value for sr in persisted_stop_reasons)

            if not has_terminal and not is_max_steps:
                # Force continuation for parallel tool execution
                aggregate_continue = True
                aggregate_stop_reason = None
        return messages_to_persist, aggregate_continue, aggregate_stop_reason

    @trace_method
    def _decide_continuation(
        self,
        agent_state: AgentState,
        tool_call_name: Optional[str],
        tool_rule_violated: bool,
        tool_rules_solver: ToolRulesSolver,
        is_final_step: bool | None,
        finish_reason: str | None = None,
    ) -> tuple[bool, str | None, LettaStopReason | None]:
        """
        In v3 loop, we apply the following rules:

        1. Did not call a tool? Loop ends

        2. Called a tool? Loop continues. This can be:
           2a. Called tool, tool executed successfully
           2b. Called tool, tool failed to execute
           2c. Called tool + tool rule violation (did not execute)

        """
        continue_stepping = True  # Default continue
        continuation_reason: str | None = None
        stop_reason: LettaStopReason | None = None

        if tool_call_name is None:
            # No tool call – if there are required-before-exit tools uncalled, keep stepping
            # and provide explicit feedback to the model; otherwise end the loop.
            uncalled = tool_rules_solver.get_uncalled_required_tools(available_tools=set([t.name for t in agent_state.tools]))
            if uncalled and not is_final_step:
                reason = f"{NON_USER_MSG_PREFIX}ToolRuleViolated: You must call {', '.join(uncalled)} at least once to exit the loop."
                return True, reason, None
            # No required tools remaining → end turn
            # Check if the LLM hit max_tokens (finish_reason == "length")
            if finish_reason == "length":
                # The MODEL's own answer was cut at the limit: the turn
                # ends with the token limit, and it says so, so that the
                # OpenAI endpoint can answer with the text and
                # finish_reason "length" instead of an error.
                return False, None, LettaStopReason(
                    stop_reason=StopReasonType.max_tokens_exceeded.value,
                    model_output_truncated=True,
                )
            return False, None, LettaStopReason(stop_reason=StopReasonType.end_turn.value)
        else:
            if tool_rule_violated:
                continue_stepping = True
                continuation_reason = f"{NON_USER_MSG_PREFIX}Continuing: tool rule violation."
            else:
                tool_rules_solver.register_tool_call(tool_call_name)

                if tool_rules_solver.is_terminal_tool(tool_call_name):
                    stop_reason = LettaStopReason(stop_reason=StopReasonType.tool_rule.value)
                    continue_stepping = False

                elif tool_rules_solver.has_children_tools(tool_call_name):
                    continue_stepping = True
                    continuation_reason = f"{NON_USER_MSG_PREFIX}Continuing: child tool rule."

                elif tool_rules_solver.is_continue_tool(tool_call_name):
                    continue_stepping = True
                    continuation_reason = f"{NON_USER_MSG_PREFIX}Continuing: continue tool rule."

                # – hard stop overrides –
                if is_final_step:
                    continue_stepping = False
                    stop_reason = LettaStopReason(stop_reason=StopReasonType.max_steps.value)
                else:
                    uncalled = tool_rules_solver.get_uncalled_required_tools(available_tools=set([t.name for t in agent_state.tools]))
                    if uncalled:
                        continue_stepping = True
                        continuation_reason = (
                            f"{NON_USER_MSG_PREFIX}Continuing, user expects these tools: [{', '.join(uncalled)}] to be called still."
                        )

                        stop_reason = None  # reset – we’re still going

            return continue_stepping, continuation_reason, stop_reason

    @trace_method
    async def _get_valid_tools(self):
        tools = self.agent_state.tools
        valid_tool_names = self.tool_rules_solver.get_allowed_tool_names(
            available_tools=set([t.name for t in tools]),
            last_function_response=self.last_function_response,
            error_on_empty=False,  # Return empty list instead of raising error
        ) or list(set(t.name for t in tools))

        # Get client tool names to filter out server tools with same name (client tools override)
        client_tool_names = {ct.name for ct in self.client_tools} if self.client_tools else set()

        # Build allowed tools from server tools, excluding those overridden by client tools
        # agent-to-agent messaging is disabled: the multi-agent tools
        # are never offered to the model
        from letta.security.agent_to_agent_gate import is_multi_agent_tool_name

        allowed_tools = [
            enable_strict_mode(t.json_schema, strict=self.agent_state.llm_config.strict)
            for t in tools
            if t.name in set(valid_tool_names) and t.name not in client_tool_names and not is_multi_agent_tool_name(t.name)
        ]

        # Merge client-side tools (use flat format matching enable_strict_mode output)
        if self.client_tools:
            for ct in self.client_tools:
                client_tool_schema = {
                    "name": ct.name,
                    "description": ct.description,
                    "parameters": ct.parameters or {"type": "object", "properties": {}},
                }
                allowed_tools.append(client_tool_schema)

        # Apply small-model constraints: simplify schemas and limit tool count
        # BEFORE runtime_override_tool_json_schema so heartbeat descriptions stay intact
        constraints = self.agent_state.llm_config.constraints
        if constraints:
            # Simplify tool schemas: strip optional params, replace enums, truncate descriptions
            if constraints.simplify_tool_schemas:
                from letta.llm_api.schema_simplifier import simplify_tool_schemas
                allowed_tools = simplify_tool_schemas(allowed_tools)

            # Limit tool count: drop non-essential tools if over max_tools
            if constraints.max_tools and len(allowed_tools) > constraints.max_tools:
                essential_names = {"send_message"}
                if self.client_tools:
                    essential_names |= {ct.name for ct in self.client_tools}

                essential = [t for t in allowed_tools if t.get("name") in essential_names]
                non_essential = [t for t in allowed_tools if t.get("name") not in essential_names]

                remaining = constraints.max_tools - len(essential)
                if remaining > 0:
                    allowed_tools = essential + non_essential[:remaining]
                else:
                    allowed_tools = essential
                self.logger.info(  # module has no `logger`
                    f"max_tools={constraints.max_tools}: kept {len(allowed_tools)} of "
                    f"{len(essential) + len(non_essential)} tools"
                )

        terminal_tool_names = {rule.tool_name for rule in self.tool_rules_solver.terminal_tool_rules}
        allowed_tools = runtime_override_tool_json_schema(
            tool_list=allowed_tools,
            response_format=self.agent_state.response_format,
            request_heartbeat=False,  # NOTE: difference for v3 (don't add request heartbeat)
            terminal_tools=terminal_tool_names,
        )
        return allowed_tools

    @trace_method
    async def _maybe_stop_after_compaction(self) -> None:
        """Decide the deferred context-ratio stop after a
        compaction attempt. If the context is STILL above the effective
        limit, stop the run (the audit detail names the compaction
        attempt); otherwise clear the pending trip and let the run
        continue."""
        if not getattr(self, "_pending_ratio_trip", None):
            return
        _floor = (
            self.token_budget.context_window_effective_limit()
            if getattr(self, "token_budget", None)
            else None
        )
        if _floor is None or (
            self.context_token_estimate is not None and self.context_token_estimate > _floor
        ):
            self.should_continue = False
            self.stop_reason = LettaStopReason(stop_reason=stop_reason_for_trip(self._pending_ratio_trip))
            await _sec.audit_run_limit_trip(
                self, f"{self._pending_ratio_trip} compaction attempted; context still above the limit"
            )
        self._pending_ratio_trip = None

    async def compact(
        self,
        messages,
        trigger_threshold: Optional[int] = None,
        compaction_settings: Optional["CompactionSettings"] = None,
        run_id: Optional[str] = None,
        step_id: Optional[str] = None,
        use_summary_role: bool = False,
        trigger: Optional[str] = None,
        context_tokens_before: Optional[int] = None,
        messages_count_before: Optional[int] = None,
        billing_context: Optional["BillingContext"] = None,
    ) -> tuple[Message, list[Message], str]:
        """Compact the current in-context messages for this agent.

        Compaction uses a summarizer LLM configuration derived from
        ``compaction_settings.model`` when provided. This mirrors how agent
        creation derives defaults from provider-specific ModelSettings, but is
        localized to summarization.

        Args:
            use_summary_role: If True, the summary message will be created with
                role=summary instead of role=user. This enables first-class
                summary message handling in the database and API responses.
            trigger: What triggered the compaction (e.g., "context_window_exceeded", "post_step_context_check").
            context_tokens_before: Token count before compaction (for stats).
            messages_count_before: Message count before compaction (for stats).
        """

        # Determine compaction settings: passed-in > agent's > global defaults
        effective_compaction_settings = compaction_settings or self.agent_state.compaction_settings

        result = await compact_messages(
            actor=self.actor,
            agent_id=self.agent_state.id,
            agent_llm_config=self.agent_state.llm_config,
            telemetry_manager=self.telemetry_manager,
            llm_client=self.llm_client,
            agent_type=self.agent_state.agent_type,
            messages=messages,
            timezone=self.agent_state.timezone,
            compaction_settings=effective_compaction_settings,
            agent_tags=self.agent_state.tags,
            tools=await self._get_valid_tools(),  # Pass json schemas including client tools for cache compatibility (for self compaction)
            trigger_threshold=trigger_threshold,
            run_id=run_id,
            step_id=step_id,
            use_summary_role=use_summary_role,
            trigger=trigger,
            context_tokens_before=context_tokens_before,
            messages_count_before=messages_count_before,
            billing_context=billing_context,
        )

        # Update the agent's context token estimate
        self.context_token_estimate = result.context_token_estimate

        return result.summary_message, result.compacted_messages, result.summary_text
