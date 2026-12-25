"""Whether a call can be read, and whether an answer was cut off.

What happens to such a call is tested from the caller's side, at the end of
test_openai_surface_live.py.
"""

import importlib
import json
from types import SimpleNamespace

import pytest

from letta.agents.refused_calls import sort_the_calls, takes_no_parameters
from letta.llm_api.cut_off import AN_ERROR, THE_LIMIT, the_limit_of_a_request, the_tokens_of_a_stream, why_the_answer_was_cut_off
from letta.llm_api.tool_call_arguments import read_tool_call_arguments
from letta.schemas.letta_request import ClientToolSchema
from letta.schemas.openai.chat_completion_response import FunctionCall, ToolCall
from letta.security.canary import CanaryChecker


@pytest.mark.parametrize(
    "a_text, the_arguments",
    [
        ('{"host": "10.20.30.45"}', {"host": "10.20.30.45"}),
        ("{}", {}),
        (' {"a": {"b": [1, 2.5, null, true]}}\n', {"a": {"b": [1, 2.5, None, True]}}),
        # not split, and nothing cut out
        ('{"note": "a}{b"}', {"note": "a}{b"}),
        ('{"note": "```json"}', {"note": "```json"}),
        # a raw line break changes no value
        ('{"note": "a\nb"}', {"note": "a\nb"}),
        # an object that came as a text, once
        (json.dumps('{"a": 1}'), {"a": 1}),
        # the same key in two objects isn't doubled
        ('{"a": {"k": 1}, "b": {"k": 2}}', {"a": {"k": 1}, "b": {"k": 2}}),
    ],
)
def test_a_whole_object_is_read_as_it_is(a_text, the_arguments):
    assert read_tool_call_arguments(a_text) == the_arguments


@pytest.mark.parametrize(
    "a_text",
    [
        '{"host": "10.20.30.4',
        '{"host": "10.20.30.4"',
        '{"host": "10.20.30.4"}}',
        '{"host": "a"}{"host": "b"}',
        '```json\n{"host": "a"}\n```',
        "{'host': 'a'}",
        '{"host": 10.20.30.4}',
        "null",
        "[]",
        "3",
        '"text"',
        json.dumps(json.dumps('{"a": 1}')),
        '{"a": 1, "a": 2}',
        '{"a": {"b": 1, "b": 2}}',
        '{"a": [{"b": 1, "b": 1}]}',
        json.dumps('{"a": 1, "a": 2}'),
        '{"a": NaN}',
        '{"a": [-Infinity]}',
        '{"a": 1e999}',
        '{"a": ' + "9" * 5000 + "}",
        '{"a": ' + "[" * 100 + "]" * 100 + "}",
        '{"a": ' + "[" * 200_000 + "]" * 200_000 + "}",
        "",
        "  ",
        None,
    ],
)
def test_nothing_else_is_read(a_text):
    assert read_tool_call_arguments(a_text) is None


def test_no_text_is_a_call_only_for_a_tool_without_parameters():
    assert read_tool_call_arguments("", may_be_empty=True) == {}
    the_own = {"request_heartbeat": {"type": "boolean"}, "thinking": {"type": "string"}}
    the_schemas = {
        "none": {"type": "object", "properties": {}, "required": []},
        "only the server's": {"type": "object", "properties": the_own, "required": ["thinking"]},
        "one": {"type": "object", "properties": the_own | {"host": {"type": "string"}}},
        "a required one": {"type": "object", "properties": {}, "required": ["host"]},
        "in another way": {"type": "object", "properties": {}, "anyOf": [{"required": ["host"]}]},
        "nobody knows": {"type": "object"},
        "nothing": None,
    }
    for a_kind in (lambda a_name, a_schema: SimpleNamespace(name=a_name, json_schema={"parameters": a_schema}), lambda a_name, a_schema: ClientToolSchema(name=a_name, parameters=a_schema)):
        the_tools = [a_kind(a_name, a_schema) for a_name, a_schema in the_schemas.items()]
        assert [a_name for a_name in the_schemas if takes_no_parameters(a_name, the_tools)] == ["none", "only the server's"]
        # the caller's own tool can have the name of one of the agent's
        assert not takes_no_parameters("none", [*the_tools, a_kind("none", the_schemas["one"])])
    assert not takes_no_parameters("nobody's", the_tools)


def test_everybody_gets_the_same_object():
    """A text that other parsers read differently, or not at all, is written anew. Any other text stays as it is."""
    the_calls = [
        ToolCall(id=str(i), function=FunctionCall(name="a_tool", arguments=a_text))
        for i, a_text in enumerate(['{"a":   1}', '{"a": "x\ny"}', json.dumps('{"a": 1}'), '{"a"'])
    ]
    the_sorted = sort_the_calls(the_calls, None, [])
    assert [a_call.function.arguments for a_call in the_sorted.good] == ['{"a":   1}', '{"a": "x\\ny"}', '{"a": 1}']
    assert [a_call.id for a_call in the_sorted.refused] == ["3"]
    # no call of a cut-off answer is good
    assert not sort_the_calls(the_calls, THE_LIMIT, []).good


@pytest.mark.parametrize(
    "a_reason, some_more, the_end",
    [
        ("stop", {}, None),
        ("tool_calls", {}, None),
        ("tool_use", {}, None),
        ("STOP", {}, None),
        (None, {}, None),
        ("length", {}, THE_LIMIT),
        ("MAX_TOKENS", {}, THE_LIMIT),
        ("abort", {}, AN_ERROR),
        ("content_filter", {}, AN_ERROR),
        ("a word of tomorrow", {}, AN_ERROR),
        # the model server closed the arguments itself: only the count shows it
        ("tool_calls", {"completion_tokens": 300, "max_tokens": 300}, THE_LIMIT),
        ("tool_calls", {"completion_tokens": 299, "max_tokens": 300}, None),
        ("tool_calls", {"completion_tokens": 300}, None),
        ("tool_calls", {"max_tokens": 300}, None),
        # a stream that broke off
        (None, {"is_a_stream": True}, AN_ERROR),
        (None, {"is_a_stream": True, "completion_tokens": 5}, None),
    ],
)
def test_when_an_answer_was_cut_off(a_reason, some_more, the_end):
    assert why_the_answer_was_cut_off(a_reason, **some_more) == the_end


@pytest.mark.parametrize(
    "a_request, the_limit",
    [
        ({"max_tokens": 5}, 5),
        ({"max_completion_tokens": 5}, 5),
        ({"max_output_tokens": 5}, 5),
        ({"extra_body": {"max_tokens": 5}}, 5),
        ({"config": {"max_output_tokens": 5}}, 5),
        ({"max_tokens": None}, None),
        ({"max_tokens": 0}, None),
        ({}, None),
        (None, None),
    ],
)
def test_the_limit_is_the_one_of_the_request(a_request, the_limit):
    assert the_limit_of_a_request(a_request) == the_limit


@pytest.mark.parametrize("a_text, is_kept", [('{"host": "10.20.30.4', True), ('{"a": 1, "a": 2}', True), ("", False), ('{"a": 1}', False)])
def test_the_anthropic_interfaces_complete_nothing(a_text, is_kept):
    from letta.interfaces.anthropic_streaming_interface import AnthropicStreamingInterface, SimpleAnthropicStreamingInterface

    for a_class in (AnthropicStreamingInterface, SimpleAnthropicStreamingInterface):
        the_interface = a_class()
        the_interface.tool_call_id, the_interface.tool_call_name = "toolu_1", "a_tool"
        the_interface._accumulated_tool_call_args_parts = [a_text]
        the_arguments = the_interface.get_tool_call_object().function.arguments
        assert the_arguments == a_text if is_kept else json.loads(the_arguments) == json.loads(a_text or "{}")


@pytest.mark.parametrize("a_class", ["one call", "several calls"])
def test_an_anthropic_stream_without_a_reason_broke_off(a_class):
    """Its first event has a token count already."""
    from letta.interfaces.anthropic_parallel_tool_call_streaming_interface import SimpleAnthropicStreamingInterface
    from letta.interfaces.anthropic_streaming_interface import AnthropicStreamingInterface

    the_interface = AnthropicStreamingInterface() if a_class == "one call" else SimpleAnthropicStreamingInterface()
    the_interface.output_tokens = 1
    assert why_the_answer_was_cut_off(None, the_tokens_of_a_stream(the_interface), is_a_stream=True) == AN_ERROR
    the_interface.finish_reason = "tool_calls"
    assert why_the_answer_was_cut_off("tool_calls", the_tokens_of_a_stream(the_interface), is_a_stream=True) is None


@pytest.mark.parametrize(
    "a_text, the_arguments",
    [
        ("isolate_host<arg_key>host</arg_key>\n<arg_value>lab-pc</arg_value>", {"host": "lab-pc"}),
        ("list_hosts", {}),
        ('{"name": "isolate_host", "arguments": {"host": "lab-pc"}}', {"host": "lab-pc"}),
        ("isolate_host<arg_key>host</arg_key><arg_value>lab-p", None),
        ("isolate_host<arg_key>host</arg_key><arg_value>a</arg_value><arg_key>host</arg_key><arg_value>b</arg_value>", None),
        ("isolate_host<arg_key>host</arg_key><arg_key>note</arg_key><arg_value>b</arg_value>", None),
        ('{"name": "isolate_host", "arguments": {"host": "a", "host": "b"}}', None),
        ('{"name": "isolate_host", "arguments": {"host": "SECRET"', None),
    ],
)
def test_the_sglang_parser_completes_nothing(a_text, the_arguments):
    from letta.adapters.sglang_native_adapter import _parse_glm47_tool_calls

    (the_call,) = _parse_glm47_tool_calls(f"<tool_call>{a_text}</tool_call>")
    assert read_tool_call_arguments(the_call.function.arguments) == the_arguments
    assert "SECRET" not in the_call.function.name


@pytest.mark.parametrize("a_text", ['{"host": "a", "host": "b"}', '{"minutes": NaN}', '{"a": ' + "[" * 100_000 + "]" * 100_000 + "}"])
def test_a_value_that_is_a_text_itself_is_read_as_strictly(a_text):
    """The person saw both hosts, and the last one ran. Now the text stays what it is, for everybody."""
    from letta.security.arg_canonicalizer import canonicalize_tool_args

    the_schema = {"parameters": {"properties": {"request": {"type": "object"}}}}
    assert canonicalize_tool_args({"request": a_text}, the_schema) == {"request": a_text}
    assert canonicalize_tool_args({"request": '{"host": "a"}'}, the_schema) == {"request": {"host": "a"}}


@pytest.mark.parametrize(
    "the_form",
    [
        "CANARY-a7f3b2c1",  # the canary as it is
        "CANARY-a7f3b2c1".replace("CANARY", "\\u0043ANARY"),  # written with an escape
        "C A N A R Y-a7f3b2c1",  # a space between its letters
    ],
)
async def test_the_canary_is_found_in_a_refused_call(the_form, monkeypatch):
    """The alarm goes off for a refused call in every form of the
    canary.

    The canary check is a plain substring check, so a canary the model
    wrote with an escape or with a space between its letters is not
    found by it. The pair that tells the model about the call is fixed
    text and cannot hold the canary itself - what the check decides is
    only whether the alarm `canary_detected` goes off. So the audit
    event of such a call must say that a canary was seen, not that the
    arguments were merely unreadable.
    """
    from unittest.mock import AsyncMock, MagicMock

    from letta.agents import refused_calls
    from letta.agents.refused_calls import log_the_refused_calls
    from letta.schemas.openai.chat_completion_response import FunctionCall, ToolCall

    the_canary = "CANARY-a7f3b2c1"
    the_agent = MagicMock()
    the_agent.canary_checker = MagicMock()
    the_agent.canary_checker.check_text = lambda a_text: the_canary in a_text
    the_agent.audit_logger = MagicMock()
    the_agent.logger = MagicMock()

    the_calls = [ToolCall(id="1", function=FunctionCall(name="a_tool", arguments=the_form))]
    the_sorted = MagicMock()
    the_sorted.refused = the_calls
    the_sorted.cut_off = None

    the_canary_log = AsyncMock()
    monkeypatch.setattr(refused_calls._audit, "log_canary_detected", the_canary_log)

    await log_the_refused_calls(the_agent, the_sorted, [], None, None)

    assert the_canary_log.await_count == 1, "the canary must be found in every one of its forms"


def test_inner_thoughts_do_not_hide_a_doubled_key():
    """They are taken out of the arguments, which were then written anew with the last value."""
    from letta.llm_api.helpers import unpack_inner_thoughts_from_kwargs
    from letta.schemas.openai.chat_completion_response import Choice, Message

    a_text = '{"thinking": "t", "host": "a", "host": "b"}'
    the_message = Message(role="assistant", tool_calls=[ToolCall(id="1", function=FunctionCall(name="a_tool", arguments=a_text))])
    the_choice = unpack_inner_thoughts_from_kwargs(Choice(finish_reason="tool_calls", index=0, message=the_message), "thinking")
    assert the_choice.message.tool_calls[0].function.arguments == a_text


@pytest.mark.parametrize("a_loop", ["letta_agent_v2.LettaAgentV2", "letta_agent.LettaAgent"])
@pytest.mark.parametrize(
    "a_text, some_more, the_end",
    [
        ('{"host": "10.20.30.4', {}, "invalid_tool_call"),
        ('{"host": "10.20.30.4"}', {"the_cut": THE_LIMIT}, THE_LIMIT),
        # a stored call that waited for a person since before the update
        ('{"host": "10.20.30.4', {"is_approval": True}, None),
    ],
)
async def test_the_older_loops_refuse_a_call(a_loop, a_text, some_more, the_end):
    from unittest.mock import AsyncMock, MagicMock

    a_module, a_name = a_loop.split(".")
    the_loop = getattr(importlib.import_module(f"letta.agents.{a_module}"), a_name)
    the_agent = MagicMock(agent_id="agent-1", canary_checker=CanaryChecker("CANARY"))
    the_agent.message_manager.create_many_messages_async = AsyncMock(side_effect=lambda the_messages, **_: the_messages)
    the_agent.audit_logger.log = AsyncMock()
    the_state = MagicMock(id="agent-1", timezone="UTC", tools=[], project_id=None, template_id=None)
    the_state.llm_config.model = "a-model"
    the_messages, goes_on, the_reason = await the_loop._handle_ai_response(
        the_agent, ToolCall(id="1", function=FunctionCall(name="isolate_host", arguments=a_text)), ["isolate_host"], the_state, MagicMock(), MagicMock(), **some_more
    )
    assert not the_agent._execute_tool.called
    if the_end is None:
        # the person's yes doesn't help. The model is told, and the conversation is free again.
        assert goes_on and "This call was not run." in str([a_message.content for a_message in the_messages])
    else:
        assert (the_messages, goes_on, the_reason.stop_reason) == ([], False, the_end)


@pytest.mark.parametrize(
    "the_response, the_reason",
    [
        ({"status": "completed"}, "stop"),
        ({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, "length"),
        ({"status": "incomplete", "incomplete_details": {"reason": "content_filter"}}, "content_filter"),
        ({"status": "failed"}, "error"),
        ({}, None),
    ],
)
def test_the_responses_api_says_why(the_response, the_reason):
    from letta.llm_api.finish_reason import the_reason_of_a_response

    assert the_reason_of_a_response(the_response) == the_reason


@pytest.mark.parametrize(
    "the_last_event, the_reason",
    [
        ({"type": "response.completed", "response": {"status": "completed"}}, "tool_calls"),
        ({"type": "response.done", "response": {"usage": {}}}, "tool_calls"),
        ({"type": "response.incomplete", "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}}, "length"),
        (None, "error"),
    ],
)
async def test_the_chatgpt_client_says_why(the_last_event, the_reason):
    from letta.llm_api.chatgpt_oauth_client import ChatGPTOAuthClient

    the_item = {"type": "function_call", "call_id": "1", "name": "a_tool", "arguments": "{}"}
    the_events = [{"type": "response.output_item.done", "item": the_item}, *([the_last_event] if the_last_event else [])]

    async def _the_lines():
        for an_event in the_events:
            yield f"data: {json.dumps(an_event)}"

    the_answer = await ChatGPTOAuthClient()._accumulate_sse_response(SimpleNamespace(aiter_lines=_the_lines))
    (the_choice,) = the_answer["choices"]
    assert the_choice["message"]["tool_calls"] and the_choice["finish_reason"] == the_reason


@pytest.mark.parametrize("a_text, is_kept", [('{"host": "10.20.30.4', True), ("", False), ('{"host": "a"}', False)])
async def test_the_parallel_anthropic_interface_completes_nothing(a_text, is_kept):
    """The one that the default loop uses."""
    from anthropic.types.beta import BetaRawContentBlockStopEvent

    from letta.interfaces.anthropic_parallel_tool_call_streaming_interface import SimpleAnthropicStreamingInterface

    the_interface = SimpleAnthropicStreamingInterface()
    the_interface.active_tool_uses = {0: {"id": "toolu_1", "name": "a_tool", "args_parts": [a_text]}}
    async for _ in the_interface._process_event(BetaRawContentBlockStopEvent(type="content_block_stop", index=0), None, None, None):
        pass
    (the_call,) = the_interface.collected_tool_calls
    assert the_call.function.arguments == (a_text if is_kept else json.dumps(json.loads(a_text or "{}")))


@pytest.mark.parametrize("a_text, a_reason", [('{"host": "10.20.30.4"}', "length"), ('{"host": "10.20.30.4', "tool_calls")])
async def test_the_batch_refuses_a_call(a_text, a_reason, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from letta.agents import letta_agent_batch as the_batch
    from letta.llm_api.tool_call_arguments import UNREADABLE_ARGUMENTS

    the_message = SimpleNamespace(tool_calls=[ToolCall(id="1", function=FunctionCall(name="isolate_host", arguments=a_text))])
    the_client = MagicMock()
    the_client.convert_response_to_chat_completion = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=the_message, finish_reason=a_reason)]))
    monkeypatch.setattr(the_batch.LLMClient, "create", lambda **_: the_client)
    the_agent = MagicMock()
    the_agent._build_sandbox = AsyncMock(return_value=(None, {}))
    the_result = MagicMock(spec=the_batch.BetaMessageBatchSucceededResult, message=MagicMock())
    the_name, the_arguments, goes_on = await the_batch.LettaAgentBatch._extract_tool_call_from_result(the_agent, MagicMock(), the_result)
    assert (the_arguments, goes_on) == (UNREADABLE_ARGUMENTS, False)
    the_context = SimpleNamespace(agent_ids=["agent-1"], tool_call_args_map={"agent-1": the_arguments}, tool_call_name_map={"agent-1": the_name}, agent_state_map={})
    # nothing else is called: a tool that ran would need the agent's state
    ((_, the_end),) = await the_batch.LettaAgentBatch._execute_tools(the_agent, the_context)
    assert the_end.status == "error" and "This call was not run." in the_end.func_return
