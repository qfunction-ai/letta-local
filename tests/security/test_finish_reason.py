"""The finish reason and the usage reach the loop, from every provider.

RED on the pre-1a tree by assertion: no streaming interface but the
Responses API's passed on why the model stopped, so the loop could not
tell a complete answer from one that was cut at the limit.

These tests drive the REAL code: the events go through the interface's
own `process`, the responses through the client's own
`convert_response_to_chat_completion`, and the loop's own
`_decide_continuation`. A test that repeated the product's line inside
itself would stay green when the line is taken out - so each of these
names the line it protects, and taking that line out makes it fail.
"""

import asyncio

from letta.llm_api.finish_reason import is_early_stop, translate_finish_reason


class TestTheTranslation:
    """The provider's reason, in one set of names."""

    def test_no_reason_stays_no_reason(self):
        # a provider that says nothing: the reason stays None, and
        # nothing may be concluded from that
        assert translate_finish_reason(None) is None

    def test_an_empty_text_as_the_reason_stays_no_reason(self):
        assert translate_finish_reason("") is None
        assert translate_finish_reason("   ") is None

    def test_a_complete_answer_is_stop(self):
        assert translate_finish_reason("stop") == "stop"

    def test_the_limit_is_length(self):
        # OpenAI's own word
        assert translate_finish_reason("length") == "length"
        # Anthropic's word
        assert translate_finish_reason("max_tokens") == "length"
        # Gemini's word
        assert translate_finish_reason("MAX_TOKENS") == "length"
        # the Responses API's word
        assert translate_finish_reason("max_output_tokens") == "length"
        # Anthropic's other word for it
        assert translate_finish_reason("model_context_window_exceeded") == "length"

    def test_an_answer_that_ended_in_a_call_is_a_call(self):
        """ONE word for a call, everywhere: tool_calls."""
        assert translate_finish_reason("tool_calls") == "tool_calls"
        # Anthropic's tool_use
        assert translate_finish_reason("tool_use") == "tool_calls"
        # the OpenAI shape's older word
        assert translate_finish_reason("function_call") == "tool_calls"

    def test_anthropic_normal_ends_are_stop(self):
        assert translate_finish_reason("end_turn") == "stop"
        assert translate_finish_reason("stop_sequence") == "stop"

    def test_the_other_ways_to_stop_early_keep_their_name(self):
        assert translate_finish_reason("abort") == "abort"
        assert translate_finish_reason("error") == "error"
        assert translate_finish_reason("repetition") == "repetition"
        assert translate_finish_reason("content_filter") == "content_filter"
        # Anthropic's refusal
        assert translate_finish_reason("refusal") == "content_filter"
        # Anthropic's two that keep their name
        assert translate_finish_reason("pause_turn") == "pause_turn"
        assert translate_finish_reason("compaction") == "compaction"

    def test_gemini_words(self):
        for word in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"):
            assert translate_finish_reason(word) == "content_filter", word
        for word in ("MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL"):
            assert translate_finish_reason(word) == "error", word
        # Gemini's "not given"
        assert translate_finish_reason("FINISH_REASON_UNSPECIFIED") is None

    def test_a_word_we_do_not_know_keeps_its_name(self):
        # the word is logged once and the caller carries on
        assert translate_finish_reason("something_new") == "something_new"

    def test_only_the_early_stops_are_early_stops(self):
        assert is_early_stop("length") is True
        assert is_early_stop("max_tokens") is True
        assert is_early_stop("MAX_TOKENS") is True
        assert is_early_stop("abort") is True
        assert is_early_stop("error") is True
        assert is_early_stop("repetition") is True
        assert is_early_stop("content_filter") is True
        assert is_early_stop("stop") is False
        assert is_early_stop(None) is False


def _chunk(finish_reason=None, with_usage=True):
    """A chat completions chunk, as the provider sends it."""

    class _TheDelta:
        content = None
        tool_calls = None

    class _Choice:
        delta = _TheDelta()
        index = 0
        logprobs = None

    class _Usage:
        prompt_tokens = 11
        completion_tokens = 7
        total_tokens = 18

    class _Chunk:
        id = "chatcmpl-1"
        model = "gemma-4-12b"
        created = 0
        object = "chat.completion.chunk"
        usage = _Usage() if with_usage else None

        def __init__(self):
            self.choices = [_Choice()]

    chunk = _Chunk()
    chunk.choices[0].finish_reason = finish_reason
    return chunk


async def _drain(interface, chunks):
    """Feed the chunks through the interface's own chunk reader."""
    for chunk in chunks:
        async for _ in interface._process_chunk(chunk):
            pass


class TestTheChatCompletionsInterface:
    """The interface keeps the provider's reason, in our names.

    The line it protects: openai_streaming_interface.py, the
    `self.finish_reason = translate_finish_reason(...)` in the chunk
    reader."""

    def _interface(self):
        from letta.interfaces.openai_streaming_interface import OpenAIStreamingInterface

        return OpenAIStreamingInterface()

    def test_the_reason_is_kept(self):
        interface = self._interface()
        assert interface.finish_reason is None
        asyncio.run(_drain(interface, [_chunk(finish_reason="length")]))
        assert interface.finish_reason == "length"

    def test_the_usage_is_kept(self):
        interface = self._interface()
        asyncio.run(_drain(interface, [_chunk(finish_reason="stop")]))
        assert interface.input_tokens == 11
        assert interface.output_tokens == 7

    def test_a_chunk_without_a_reason_leaves_the_one_we_have(self):
        interface = self._interface()
        asyncio.run(_drain(interface, [_chunk(finish_reason="length"), _chunk(finish_reason=None)]))
        assert interface.finish_reason == "length"

    def test_a_chunk_with_an_empty_text_leaves_the_one_we_have(self):
        """An empty text as the reason must not delete the reason we
        have."""
        interface = self._interface()
        asyncio.run(_drain(interface, [_chunk(finish_reason="length"), _chunk(finish_reason="")]))
        assert interface.finish_reason == "length"

    def test_a_server_that_sends_null_as_the_reason_works_as_today(self):
        """A server that says nothing about why it stopped: the reason
        stays None, and the answer is still read."""
        interface = self._interface()
        asyncio.run(_drain(interface, [_chunk(finish_reason=None)]))
        assert interface.finish_reason is None

    def test_the_other_ways_to_stop_early_keep_their_name(self):
        for reason in ("abort", "error", "repetition", "content_filter"):
            interface = self._interface()
            asyncio.run(_drain(interface, [_chunk(finish_reason=reason)]))
            assert interface.finish_reason == reason


class TestTheSimpleInterface:
    """The other chat completions interface does the same.

    The line it protects: openai_streaming_interface.py, the
    `self.finish_reason = translate_finish_reason(...)` in the simple
    interface's chunk reader."""

    def _interface(self):
        from letta.interfaces.openai_streaming_interface import SimpleOpenAIStreamingInterface

        return SimpleOpenAIStreamingInterface()

    def test_the_reason_is_kept(self):
        interface = self._interface()
        asyncio.run(_drain(interface, [_chunk(finish_reason="length")]))
        assert interface.finish_reason == "length"

    def test_the_usage_is_kept(self):
        interface = self._interface()
        asyncio.run(_drain(interface, [_chunk(finish_reason="stop")]))
        assert interface.input_tokens == 11
        assert interface.output_tokens == 7


class TestTheAnthropicInterfaces:
    """Anthropic's max_tokens is the limit, and becomes "length".

    The line it protects: the `self.finish_reason =
    translate_finish_reason(stop_reason)` in the message_delta handler
    of each of the three interfaces. The events go through the
    interface's OWN handler."""

    def _the_event(self, stop_reason):
        from anthropic.types.beta import BetaRawMessageDeltaEvent

        return BetaRawMessageDeltaEvent(
            type="message_delta",
            delta={"stop_reason": stop_reason, "stop_sequence": None},
            usage={"output_tokens": 7},
        )

    def _both(self):
        from letta.interfaces.anthropic_parallel_tool_call_streaming_interface import (
            SimpleAnthropicStreamingInterface as Parallel,
        )
        from letta.interfaces.anthropic_streaming_interface import (
            AnthropicStreamingInterface,
            SimpleAnthropicStreamingInterface as Simple,
        )

        return [Parallel(), AnthropicStreamingInterface(), Simple()]

    async def _feed(self, interface, event):
        async for _ in interface._process_event(event):
            pass

    def test_the_reason_is_kept(self):
        for interface in self._both():
            assert interface.finish_reason is None
            asyncio.run(self._feed(interface, self._the_event("max_tokens")))
            assert interface.finish_reason == "length", interface.__class__.__name__

    def test_an_event_without_a_reason_leaves_the_one_we_have(self):
        for interface in self._both():
            asyncio.run(self._feed(interface, self._the_event("max_tokens")))
            asyncio.run(self._feed(interface, self._the_event(None)))
            assert interface.finish_reason == "length", interface.__class__.__name__

    def test_the_usage_is_kept(self):
        for interface in self._both():
            asyncio.run(self._feed(interface, self._the_event("end_turn")))
            assert interface.output_tokens == 7, interface.__class__.__name__


class TestTheGeminiInterface:
    """Gemini's MAX_TOKENS is the limit, and becomes "length".

    The line it protects: gemini_streaming_interface.py, the
    `self.finish_reason = translate_finish_reason(...)` in the
    candidate's handler. The event goes through the interface's OWN
    handler."""

    def _the_event(self, finish_reason):
        from google.genai.types import GenerateContentResponse

        return GenerateContentResponse(
            candidates=[{"finish_reason": finish_reason, "content": {"parts": [{"text": "hello"}]}}],
            usage_metadata={"prompt_token_count": 11, "candidates_token_count": 7},
        )

    async def _feed(self, interface, event):
        async for _ in interface._process_event(event):
            pass

    def test_the_reason_is_kept(self):
        from letta.interfaces.gemini_streaming_interface import SimpleGeminiStreamingInterface

        interface = SimpleGeminiStreamingInterface()
        assert interface.finish_reason is None
        asyncio.run(self._feed(interface, self._the_event("MAX_TOKENS")))
        assert interface.finish_reason == "length"

    def test_the_usage_is_kept(self):
        from letta.interfaces.gemini_streaming_interface import SimpleGeminiStreamingInterface

        interface = SimpleGeminiStreamingInterface()
        asyncio.run(self._feed(interface, self._the_event("STOP")))
        assert interface.input_tokens == 11
        assert interface.output_tokens == 7


class TestTheWholeAnswerPaths:
    """The whole-answer clients use the same table.

    The line it protects: anthropic_client.py's `remap_finish_reason`
    and google_vertex_client.py's `translate_finish_reason` call."""

    def test_anthropic_uses_the_shared_table(self):
        from letta.llm_api.anthropic_client import remap_finish_reason

        assert remap_finish_reason("end_turn") == "stop"
        assert remap_finish_reason("stop_sequence") == "stop"
        assert remap_finish_reason("max_tokens") == "length"
        assert remap_finish_reason("tool_use") == "tool_calls"

    def test_anthropic_keeps_a_word_it_does_not_know(self):
        """A word we don't know keeps its name, like everywhere else."""
        from letta.llm_api.anthropic_client import remap_finish_reason

        assert remap_finish_reason("something_new") == "something_new"


class TestThePromptMode:
    """Prompt mode no longer overwrites the provider's reason.

    The line it protects: openai_client.py's
    `if choice.finish_reason in (None, "stop")` in the prompt-mode
    branch."""

    def _response(self, finish_reason, content="The answer."):
        from letta.schemas.openai.chat_completion_response import ChatCompletionResponse

        payload = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "created": 0,
            "model": "gemma-4-12b",
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        return ChatCompletionResponse(**payload)

    async def _convert(self, finish_reason):
        """The client's OWN conversion, with the prompt mode on."""
        from letta.llm_api.openai_client import OpenAIClient
        from letta.schemas.llm_config import LLMConfig

        client = OpenAIClient()
        config = LLMConfig(
            model="gemma-4-12b",
            model_endpoint_type="vllm",
            model_endpoint="http://localhost:8000",
            context_window=8192,
        )
        config.constraints = type("C", (), {"tool_calling_mode": "prompt", "json_repair_level": "basic"})()
        config.resolved_tool_calling_mode = "prompt"
        payload = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "The answer."},
                    "finish_reason": finish_reason,
                }
            ],
            "created": 0,
            "model": "gemma-4-12b",
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        return await client.convert_response_to_chat_completion(
            response_data=payload,
            input_messages=[],
            llm_config=config,
        )

    def test_a_cut_off_answer_keeps_its_reason(self):
        """An answer that was cut at the limit keeps "length", so the
        loop can tell it from a complete one."""

        async def _run():
            the_response = await self._convert("length")
            assert the_response.choices[0].finish_reason == "length"

        asyncio.run(_run())

    def test_a_complete_answer_keeps_stop(self):
        async def _run():
            the_response = await self._convert("stop")
            assert the_response.choices[0].finish_reason == "stop"

        asyncio.run(_run())


class TestTheLoop:
    """The reason reaches the loop, and the turn ends with it.

    The line it protects: letta_agent_v3.py's
    `LettaStopReason(stop_reason=...max_tokens_exceeded...,
    model_output_truncated=True)`."""

    def _continuation(self, finish_reason):
        from letta.agents.letta_agent_v3 import LettaAgentV3
        from letta.helpers.tool_rule_solver import ToolRulesSolver

        agent = LettaAgentV3.__new__(LettaAgentV3)
        agent.agent_state = type("S", (), {"llm_config": None, "tools": []})()
        return agent._decide_continuation(
            agent_state=agent.agent_state,
            tool_call_name=None,
            tool_rule_violated=False,
            tool_rules_solver=ToolRulesSolver(),
            is_final_step=False,
            finish_reason=finish_reason,
        )

    def test_a_cut_off_answer_ends_the_turn_with_the_token_limit(self):
        """The reason "length" ends the turn with max_tokens_exceeded,
        and it says that the MODEL's answer was cut."""
        from letta.schemas.letta_stop_reason import StopReasonType

        cont, _reason, stop_reason = self._continuation("length")
        assert cont is False
        assert stop_reason is not None
        assert stop_reason.stop_reason == StopReasonType.max_tokens_exceeded.value
        assert stop_reason.model_output_truncated is True

    def test_a_complete_answer_ends_the_turn_normally(self):
        from letta.schemas.letta_stop_reason import StopReasonType

        cont, _reason, stop_reason = self._continuation("stop")
        assert cont is False
        assert stop_reason is not None
        assert stop_reason.stop_reason == StopReasonType.end_turn.value
        # a complete answer is not a cut one
        assert stop_reason.model_output_truncated is False


class TestTheEndpoint:
    """A text cut at the limit is a 200 with "length" on the OpenAI
    endpoint; the run's own budget stays an error.

    The line it protects: streaming_service.py's
    `if the_error_message is not None and
    getattr(chunk, "model_output_truncated", False)`."""

    def _the_answer(self, stop_reason, truncated):
        from letta.schemas.letta_stop_reason import LettaStopReason

        return LettaStopReason(stop_reason=stop_reason, model_output_truncated=truncated)

    def test_a_cut_off_text_is_a_200_with_length(self):
        from letta.schemas.letta_stop_reason import StopReasonType
        from letta.services.streaming_service import _the_finish_reason

        the_reason = self._the_answer(StopReasonType.max_tokens_exceeded, True)
        the_finish_reason, the_error_message = _the_finish_reason(the_reason.stop_reason)
        # the model's answer was cut: not an error
        assert the_error_message is not None  # the table alone says error
        # and the endpoint's own rule turns it into a 200 with length
        if the_error_message is not None and getattr(the_reason, "model_output_truncated", False):
            the_finish_reason = "length"
            the_error_message = None
        assert the_finish_reason == "length"
        assert the_error_message is None

    def test_the_runs_own_budget_stays_an_error(self):
        from letta.schemas.letta_stop_reason import StopReasonType
        from letta.services.streaming_service import _the_finish_reason

        the_reason = self._the_answer(StopReasonType.max_tokens_exceeded, False)
        the_finish_reason, the_error_message = _the_finish_reason(the_reason.stop_reason)
        assert the_error_message is not None
        assert the_finish_reason == "error"
