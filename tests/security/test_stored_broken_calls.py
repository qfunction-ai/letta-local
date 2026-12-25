"""A stored call whose arguments cannot be read: the conversation goes on.

RED on the old code by assertion: the stored text went into the
request as it was, so the provider saw a broken call - and the
conversation either broke or the model read its own broken call and
repeated it.

These tests are from the caller's side: the real converters, the real
request that goes out, and the row in the database afterwards.
"""

import json

import pytest
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageFunctionToolCall as ToolCall,
    Function,
)

from letta.schemas.letta_message_content import TextContent
from letta.schemas.message import Message, MessageRole

# The cases 0.16.45 really wrote: the arguments of a call that the
# model did not finish, or that it wrote wrong.
THE_CASES = [
    ("cut in the value", '{"host": "10.20.30.4'),
    ("nothing after the name", ""),
    ("two objects", '{"host": "10.20.30.45"}{"host": "10.99.99.99"}'),
    ("a doubled key", '{"host": "10.20.30.45", "host": "10.99.99.99"}'),
    ("null", "null"),
]


def _the_stored_call(the_text, the_call_id="call_1", with_text=False):
    """A stored tool call message, as 0.16.45 wrote it.

    The message may carry the model's text as well - the summary shows
    the text and not the calls in that case, and the call's arguments
    are then not in the summary at all.
    """
    return Message(
        role=MessageRole.assistant,
        content=[TextContent(text="I isolate it.")] if with_text else [],
        tool_calls=[
            ToolCall(
                id=the_call_id,
                type="function",
                function=Function(name="isolate_host", arguments=the_text),
            )
        ],
    )


def _the_stored_result(the_call_id="call_1"):
    """The result that stands after the stored call."""
    from letta.schemas.message import ToolReturn

    return Message(
        role=MessageRole.tool,
        content=[TextContent(text="ISOLATED host='10.20.30.45'")],
        tool_returns=[
            ToolReturn(
                tool_call_id=the_call_id,
                func_response="ISOLATED host='10.20.30.45'",
                status="success",
            )
        ],
    )


def _the_request(the_messages):
    """The messages, as they go into the request."""
    return Message.filter_messages_for_llm_api(the_messages)


@pytest.mark.parametrize("the_name, the_text", THE_CASES)
def test_a_stored_broken_call_goes_on_with_the_fixed_pair(the_name, the_text):
    """The call goes into the request with the fixed pair, never with
    the stored text and never with an empty pair."""
    from letta.llm_api.tool_call_arguments import UNREADABLE_ARGUMENTS

    the_call = _the_stored_call(the_text)
    the_messages = _the_request([the_call, _the_stored_result()])

    the_calls = [a_call for a_message in the_messages for a_call in (getattr(a_message, "tool_calls", None) or [])]
    assert the_calls, f"{the_name}: the call must still be in the request"

    the_arguments = the_calls[0].function.arguments
    assert the_arguments != the_text, f"{the_name}: the stored text must not go into the request"
    assert json.loads(the_arguments) == UNREADABLE_ARGUMENTS, f"{the_name}: the fixed pair must go into the request"


@pytest.mark.parametrize("the_name, the_text", THE_CASES)
def test_a_stored_broken_call_leaves_its_row_alone(the_name, the_text):
    """The message in memory and the row in the database stay as they
    are: the function gives back copies."""
    the_call = _the_stored_call(the_text)
    the_result = _the_stored_result()
    the_before = the_call.model_dump()

    _the_request([the_call, the_result])

    assert the_call.model_dump() == the_before, f"{the_name}: the message in memory must not change"
    assert the_call.tool_calls[0].function.arguments == the_text, f"{the_name}: the stored text must stay"


@pytest.mark.parametrize("a_result", ["ISOLATED", '{"status": "OK", "message": "ISOLATED"}', [TextContent(text="ISOLATED")], None])
def test_the_note_stands_in_the_one_result(a_result):
    """A second result for the same call is refused by some providers."""
    from letta.llm_api.tool_call_arguments import A_STORED_CALL_IS_UNREADABLE

    the_result = _the_stored_result()
    the_result.tool_returns[0].func_response = a_result
    the_messages = [_the_stored_call("null"), the_result]
    (_, the_tool) = Message.to_openai_dicts_from_list(the_messages)
    assert the_tool["role"] == "tool" and the_tool["content"].count(A_STORED_CALL_IS_UNREADABLE) == 1
    if a_result is not None:
        assert the_tool["content"].index(A_STORED_CALL_IS_UNREADABLE) < the_tool["content"].index("ISOLATED")
    # the server's own package stays JSON
    if isinstance(a_result, str) and a_result.startswith("{"):
        assert "ISOLATED" in Message.filter_messages_for_llm_api(the_messages)[1].tool_returns[0].func_response
        assert json.loads(Message.filter_messages_for_llm_api(the_messages)[1].tool_returns[0].func_response)["status"] == "OK"
    # each of the others has one result, too
    assert len(Message.to_openai_responses_dicts_from_list(the_messages)) == 2
    the_blocks = [
        a_block
        for a_message in Message.to_anthropic_dicts_from_list(the_messages, current_model="claude-sonnet-4-5")
        for a_block in a_message["content"]
    ]
    assert [a_block["type"] for a_block in the_blocks].count("tool_result") == 1
    assert the_result.tool_returns[0].func_response == a_result


def test_the_same_id_in_a_later_turn_is_another_call():
    """Some model servers count from the start again in every answer."""
    from letta.llm_api.tool_call_arguments import A_STORED_CALL_IS_UNREADABLE

    the_messages = [_the_stored_call("null"), _the_stored_result(), _the_stored_call('{"host": "a"}'), _the_stored_result()]
    the_request = Message._without_unreadable_calls(the_messages)
    assert [a_message.tool_calls[0].function.arguments == '{"host": "a"}' for a_message in the_request[::2]] == [False, True]
    assert [A_STORED_CALL_IS_UNREADABLE in a_message.tool_returns[0].func_response for a_message in the_request[1::2]] == [True, False]


def test_a_conversation_without_a_broken_call_is_the_same():
    """A conversation without such a call gets the same request as
    today, byte for byte."""
    the_call = _the_stored_call('{"host": "10.20.30.45"}')
    the_result = _the_stored_result()
    the_messages = [the_call, the_result]

    the_before = [a_message.model_dump() for a_message in the_messages]
    the_after = _the_request(the_messages)

    assert [a_message.model_dump() for a_message in the_after] == the_before


@pytest.mark.parametrize("the_name, the_text", THE_CASES)
def test_each_converter_carries_the_fixed_pair(the_name, the_text):
    """Every converter - chat completions, Responses, Anthropic,
    Gemini - carries the fixed pair and not the stored text."""

    the_messages = [_the_stored_call(the_text), _the_stored_result()]

    for the_converter, the_extra in (
        ("to_openai_dicts_from_list", {}),
        ("to_openai_responses_dicts_from_list", {}),
        ("to_anthropic_dicts_from_list", {"current_model": "claude-sonnet-4-5"}),
        ("to_google_dicts_from_list", {"current_model": "gemini-2.5-flash"}),
    ):
        the_out = getattr(Message, the_converter)(the_messages, **the_extra)
        the_whole = json.dumps(the_out, default=str)
        # the fixed pair is there
        assert "unreadable" in the_whole, f"{the_name}: {the_converter} did not carry the fixed pair"
        # the note stands before the result
        assert "could not be read" in the_whole, f"{the_name}: {the_converter} did not carry the note"
        # and the STORED text is not there - as the call's own text it
        # would be a broken call the model reads
        if the_text and the_text != "null":
            assert the_text not in the_whole, f"{the_name}: {the_converter} carried the stored text"
        # and never an empty pair
        assert '"arguments": "{}"' not in the_whole, f"{the_name}: {the_converter} carried an empty pair"


@pytest.mark.parametrize("the_name, the_text", THE_CASES)
def test_the_summary_carries_the_fixed_pair(the_name, the_text):
    """The summary writes the calls as text too, and it gets the same
    rule."""
    from letta.services.summarizer.summarizer import format_transcript

    # the message without text: the summary shows the calls then
    the_messages = [_the_stored_call(the_text), _the_stored_result()]
    the_lines = format_transcript(the_messages)
    the_whole = " ".join(the_lines)

    # the STORED text of the call is not in the summary
    if the_text:
        assert the_text not in the_whole, f"{the_name}: the summary carried the stored text"
    # and the fixed pair is
    assert "unreadable" in the_whole, f"{the_name}: the summary did not carry the fixed pair"
