"""Which of the model's calls may go on at all? Decided once, right after the answer.

A call that is refused here never reaches the policy check, a person, the
caller, a tool or the conversation. The loops see only the calls that are left.
"""

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional

from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall as OpenAIToolCall, Function as OpenAIFunction

from letta.llm_api.cut_off import the_limit_of_a_request, the_tokens_of_a_stream, why_the_answer_was_cut_off
from letta.llm_api.tool_call_arguments import (
    UNREADABLE_ARGUMENTS,
    UNREADABLE_RESULT,
    is_the_text_of,
    read_tool_call_arguments,
)
from letta.local_llm.constants import INNER_THOUGHTS_KWARG
from letta.schemas.enums import MessageRole
from letta.schemas.letta_message_content import TextContent
from letta.schemas.letta_request import ClientToolSchema
from letta.schemas.letta_stop_reason import LettaStopReason, StopReasonType
from letta.schemas.message import Message, ToolReturn
from letta.schemas.openai.chat_completion_response import ToolCall
from letta.security import audit_helpers as _audit
from letta.server.rest_api.utils import create_letta_messages_from_llm_response
from letta.system import package_function_response

# how often in one turn the model is told that a call couldn't be read
MAX_UNREADABLE_ANSWERS = 2

CUT_OFF_REASON = "tool_call_cut_off"
UNREADABLE_REASON = "tool_call_unreadable"
AN_UNKNOWN_TOOL = "unknown_tool"

# the server's own fields, which the model fills in with every call
_NOT_THE_TOOLS_OWN = frozenset({"request_heartbeat", INNER_THOUGHTS_KWARG})


@dataclass
class SortedCalls:
    """The calls that may go on, those that may not, and why the answer was cut off, if it was."""

    good: List[ToolCall] = field(default_factory=list)
    refused: List[ToolCall] = field(default_factory=list)
    cut_off: Optional[str] = None


def _says_that_it_takes_nothing(a_tool: Any) -> bool:
    the_parameters = a_tool.parameters if isinstance(a_tool, ClientToolSchema) else (getattr(a_tool, "json_schema", None) or {}).get("parameters")
    if not isinstance(the_parameters, dict) or not isinstance(the_parameters.get("properties"), dict):
        return False
    the_names = {*the_parameters["properties"], *(the_parameters.get("required") or [])}
    # a schema with anything else, such as `anyOf`, can ask for parameters in another way
    return not the_names - _NOT_THE_TOOLS_OWN and set(the_parameters) <= {"type", "properties", "required", "additionalProperties"}


def takes_no_parameters(the_name: str, the_tools: Iterable[Any]) -> bool:
    """True only if the tool's schema says that it has no parameters of its own."""
    the_tools = [a_tool for a_tool in the_tools or [] if a_tool.name == the_name]
    return bool(the_tools) and all(_says_that_it_takes_nothing(a_tool) for a_tool in the_tools)


def sort_the_calls(the_calls: List[ToolCall], the_cut: Optional[str], the_tools: Iterable[Any]) -> SortedCalls:
    """No call of a cut-off answer is good, even if it can be read."""
    if the_cut:
        return SortedCalls(refused=list(the_calls), cut_off=the_cut if the_calls else None)
    the_sorted = SortedCalls()
    for a_call in the_calls:
        the_text = a_call.function.arguments
        the_arguments = read_tool_call_arguments(the_text, may_be_empty=takes_no_parameters(a_call.function.name, the_tools))
        if the_arguments is None:
            the_sorted.refused.append(a_call)
            continue
        if not is_the_text_of(the_text or "", the_arguments):
            # written anew: a person, the caller, the tool and the conversation get one object
            a_call = a_call.model_copy(deep=True)
            a_call.function.arguments = json.dumps(the_arguments)
        the_sorted.good.append(a_call)
    return the_sorted


def can_be_read(a_call: ToolCall, the_tools: Iterable[Any]) -> bool:
    return bool(sort_the_calls([a_call], None, the_tools).good)


def why_this_answer_was_cut_off(the_adapter: Any) -> Optional[str]:
    """Compares this one answer with the limit of its own request."""
    the_interface = getattr(the_adapter, "interface", None)
    the_tokens = the_adapter.usage.completion_tokens if the_interface is None else the_tokens_of_a_stream(the_interface)
    return why_the_answer_was_cut_off(
        the_adapter.finish_reason,
        completion_tokens=the_tokens,
        max_tokens=the_limit_of_a_request(the_adapter.request_data),
        is_a_stream=the_adapter.supports_token_streaming(),
    )


async def log_the_refused_calls(an_agent: Any, the_sorted: SortedCalls, the_tools: Iterable[Any], step_id: Optional[str], run_id: Optional[str]) -> None:
    """One event for each refused call. It holds no arguments, and a name only if it is the name of a tool that the agent has."""
    if not the_sorted.refused:
        return
    the_reason = CUT_OFF_REASON if the_sorted.cut_off else UNREADABLE_REASON
    the_names = {a_tool.name for a_tool in the_tools or []}
    if the_sorted.cut_off:
        an_agent.logger.warning("The model's answer was cut off. None of its calls runs.")
    else:
        an_agent.logger.warning("The arguments of a call can't be read. The call does not run.")
    for a_call in the_sorted.refused:
        the_name = a_call.function.name if a_call.function.name in the_names else AN_UNKNOWN_TOOL
        the_text = a_call.function.arguments or ""
        # a text that can't be parsed can still hold the canary with
        # escapes in it, or with a space between its letters
        if any(
            an_agent.canary_checker.check_text(a_form)
            for a_form in (the_text, _without_escapes(the_text), _without_spaces(the_text))
        ):
            await _audit.log_canary_detected(
                an_agent.audit_logger, an_agent.agent_id, an_agent.actor, the_name, step_id, run_id, attribution=an_agent.attribution
            )
            continue
        await _audit.log_tool_denied(
            an_agent.audit_logger, an_agent.agent_id, an_agent.actor, the_name, the_reason, step_id, run_id, attribution=an_agent.attribution
        )


def _without_escapes(the_text: str) -> str:
    return re.sub(r"\\u([0-9a-fA-F]{4})", lambda a_match: chr(int(a_match[1], 16)), the_text)


def _without_spaces(the_text: str) -> str:
    """The text without the spaces between its letters.

    The canary check is a plain substring check, so a canary that the
    model wrote with a space between its letters is not found by it.

    What this form is for: the alarm `canary_detected` goes off for a
    refused call whose arguments carry the canary in ANY form. The
    pair that tells the model about the call is fixed text, so it
    cannot hold the canary itself - this check decides only whether
    the alarm goes off.
    """
    return re.sub(r"\s+", "", the_text)


def the_messages_without_the_calls(
    agent_state: Any, the_content: Optional[list], message_id: Optional[str], step_id: Optional[str], run_id: Optional[str]
) -> List[Message]:
    """What is stored of an answer whose calls were all refused: its thinking and its text, and nothing of a call."""
    if not the_content:
        return []
    return create_letta_messages_from_llm_response(
        agent_id=agent_state.id,
        model=agent_state.llm_config.model,
        function_name=None,
        function_arguments=None,
        tool_execution_result=None,
        tool_call_id=None,
        function_response=None,
        timezone=agent_state.timezone,
        continue_stepping=False,
        reasoning_content=the_content,
        pre_computed_assistant_message_id=message_id,
        step_id=step_id,
        run_id=run_id,
        is_approval_response=False,
        force_set_request_heartbeat=False,
        add_heartbeat_on_continue=False,
    )


@dataclass
class TheUnreadablePair:
    """What the model is told about a call that couldn't be read. Only the next request has it, and it is never stored."""

    messages: List[Message]
    # the stored thinking and text of the same answer: in the next request the pair takes their place
    takes_the_place_of: Optional[str] = None

    def added_to(self, the_messages: List[Message]) -> List[Message]:
        if self.takes_the_place_of and the_messages and the_messages[-1].id == self.takes_the_place_of:
            the_messages = the_messages[:-1]
        return [*the_messages, *self.messages]


def make_the_unreadable_pair(
    agent_state: Any, the_refused: List[ToolCall], the_tools: Iterable[Any], the_stored: Optional[Message] = None
) -> TheUnreadablePair:
    """The calls again, each with the fixed arguments, and the fixed result. A pair, because templates refuse a call without a result."""
    the_names = {a_tool.name for a_tool in the_tools or []}
    the_calls = []
    for a_call in the_refused:
        the_name = a_call.function.name if a_call.function.name in the_names else AN_UNKNOWN_TOOL
        the_function = OpenAIFunction(name=the_name, arguments=json.dumps(UNREADABLE_ARGUMENTS))
        the_calls.append(OpenAIToolCall(id=f"call_{uuid.uuid4().hex[:24]}", type="function", function=the_function))
    the_result = package_function_response(False, UNREADABLE_RESULT, agent_state.timezone)
    the_same = {"agent_id": agent_state.id, "model": agent_state.llm_config.model}
    return TheUnreadablePair(
        messages=[
            Message(
                role=MessageRole.assistant,
                content=list(the_stored.content or []) if the_stored else [],
                tool_calls=the_calls,
                step_id=the_stored.step_id if the_stored else None,  # says which model thought it
                **the_same,
            ),
            Message(
                role=MessageRole.tool,
                content=[TextContent(text=the_result) for _ in the_calls],
                tool_calls=[],
                tool_call_id=the_calls[0].id,
                name=the_calls[0].function.name,
                tool_returns=[ToolReturn(tool_call_id=a_call.id, status="error", func_response=the_result) for a_call in the_calls],
                **the_same,
            ),
        ],
        takes_the_place_of=the_stored.id if the_stored else None,
    )


async def end_a_turn_of_an_older_type(
    an_agent: Any,
    a_call: ToolCall,
    the_cut: Optional[str],
    the_tools: Iterable[Any],
    step_id: Optional[str],
    run_id: Optional[str],
) -> Optional[LettaStopReason]:
    """The same two rules for the older agent types, where every answer is one call.

    None: the call may go on. Otherwise the turn ends here, without a second try.
    """
    the_sorted = sort_the_calls([a_call], the_cut, the_tools)
    await log_the_refused_calls(an_agent, the_sorted, the_tools, step_id, run_id)
    if the_sorted.refused:
        return the_stop_reason(the_sorted)
    a_call.function.arguments = the_sorted.good[0].function.arguments
    return None


def the_stop_reason(the_sorted: SortedCalls) -> LettaStopReason:
    """How a turn ends that a refused call ended. Not `model_output_truncated`: that marks a text, which the caller can use."""
    return LettaStopReason(stop_reason=the_sorted.cut_off or StopReasonType.invalid_tool_call.value)
