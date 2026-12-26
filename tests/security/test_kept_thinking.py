"""Whose thinking goes back to the model, and how much of it. What reaches the server is in test_openai_surface_live.py."""

import pytest

from letta.errors import LettaInvalidArgumentError
from letta.llm_api import kept_thinking
from letta.schemas.agent import CreateAgent
from letta.schemas.letta_message_content import ReasoningContent, TextContent
from letta.schemas.letta_request import CreateBatch, LettaRequest
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message
from letta.services.summarizer.summarizer_sliding_window import count_tokens
from letta.settings import model_settings

_THE_ADDRESS = "http://localhost:8000/v1"


def _the_config(the_window=30_000, the_type="vllm", the_model="a-model"):
    return LLMConfig(model=the_model, model_endpoint_type=the_type, model_endpoint=_THE_ADDRESS, context_window=the_window)


def _a_message(the_role, the_text=None, the_thought=None, the_model="a-model", the_step=None):
    the_content = [ReasoningContent(is_native=True, reasoning=the_thought)] if the_thought else []
    the_content += [TextContent(text=the_text)] if the_text else []
    return Message(role=the_role, content=the_content, model=the_model, step_id=the_step)


@pytest.fixture
def the_steps(monkeypatch):
    """Step -> the model and the address that thought."""
    the_known = {"step-1": ("a-model", _THE_ADDRESS), "step-2": ("a-model", _THE_ADDRESS), "step-3": ("another", _THE_ADDRESS)}

    async def _who(the_ids, the_actor):
        return {an_id: the_known[an_id] for an_id in the_ids if an_id in the_known}

    monkeypatch.setattr(kept_thinking, "_who_thought_it", _who)
    monkeypatch.setattr(kept_thinking, "_THE_RATIOS", {})
    return the_known


async def _sent(the_messages, the_config=None):
    the_new = await kept_thinking.with_the_thinking_that_is_sent(the_messages, the_config or _the_config())
    return [a_message.get("reasoning") for a_message in Message.to_openai_dicts_from_list(the_new) if a_message["role"] == "assistant"]


_A_START = [_a_message("system", "rules"), _a_message("user", "hello", the_model=None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "the_messages, wanted",
    [
        ([_a_message("assistant", "t", "one", the_step="step-1"), _a_message("assistant", "t", "two", the_step="step-2")], ["one", "two"]),
        ([_a_message("assistant", "t", "one", the_step="step-3"), _a_message("assistant", "t", "two", the_step="step-2")], [None, "two"]),
        # nobody knows who thought it
        ([_a_message("assistant", "t", "one"), _a_message("assistant", "t", "two", the_step="step-9")], [None, None]),
        # what the server writes names the model, a caller's message doesn't
        ([_a_message("assistant", "t", "one", the_step="step-1"), _a_message("user", "go on"), _a_message("assistant", "t")], ["one", None]),
        ([_a_message("assistant", "t", "one", the_step="step-1"), _a_message("user", "go on", the_model=None), _a_message("assistant", "t")], [None, None]),
        # after a summary, the rest is this turn
        ([_a_message("assistant", "t", "one", the_step="step-1"), _a_message("summary", "s"), _a_message("assistant", "t", "two", the_step="step-2")], [None, "two"]),
        # a caller wrote it before it was refused
        ([_a_message("assistant", "t", "one", the_model=None, the_step="step-1")], [None]),
    ],
)
async def test_whose_thinking_is_sent(the_steps, the_messages, wanted):
    the_messages = [*_A_START, *the_messages]
    the_copies = [a_message.model_copy(deep=True) for a_message in the_messages]
    assert await _sent(the_messages) == wanted
    assert the_messages == the_copies, "what is stored has changed"


@pytest.mark.asyncio
async def test_the_operators_list(the_steps, monkeypatch):
    the_messages = [*_A_START, _a_message("assistant", "t", "one", the_step="step-1")]
    monkeypatch.setattr(model_settings, "vllm_models_without_kept_thinking", "another, a-model")
    assert await _sent(the_messages) == [None]
    monkeypatch.setattr(model_settings, "vllm_models_without_kept_thinking", "a-model-2")
    assert await _sent(the_messages) == ["one"]


@pytest.mark.asyncio
async def test_the_counter_counts_what_is_sent(the_steps):
    """The thinking of this turn, as far as it fits, and nothing of an earlier one."""
    the_thought = "word " * 2_000
    the_turn = [*_A_START, _a_message("assistant", "t", the_thought, the_step="step-1")]
    the_next = [*the_turn, _a_message("user", "and now?", the_model=None)]
    the_size = len(the_thought) // 4 * 2.5  # as every estimate for a local model
    with_it, without_it = [await count_tokens(None, _the_config(), some_messages) for some_messages in (the_turn, the_next)]
    assert with_it - without_it > the_size * 0.9
    assert await count_tokens(None, _the_config(the_window=5_000), the_turn) < the_size * 0.5
    assert await count_tokens(None, _the_config(), the_turn, beside=25_000) < the_size * 0.5


def _a_request(*the_sizes):
    return {"messages": [{"role": "assistant", "content": "t", "reasoning": "x" * 4 * a_size} for a_size in the_sizes], "tools": []}


def _the_kept(the_request):
    return [len(a_message.get("reasoning", "")) // 4 for a_message in the_request["messages"]]


def test_the_oldest_goes_first(the_steps):
    the_request = _a_request(10_000, 9_000, 8_000)
    kept_thinking.make_it_fit(the_request, _the_config())
    assert _the_kept(the_request) == [0, 9_000, 8_000]
    the_request = _a_request(10_000, 9_000, 8_000)
    kept_thinking.make_it_fit(the_request, _the_config(), not_even_the_last=True)
    assert not kept_thinking.carries_thinking(the_request)


def test_the_estimate_learns_from_the_model_server(the_steps):
    the_config, the_request = _the_config(), _a_request(5_000, 5_000)
    # the server counts three times as much, so the thinking is three times as much too
    assert kept_thinking.what_must_stay(the_config, the_request, 30_100) < 200
    kept_thinking.make_it_fit(the_request, the_config)
    assert _the_kept(the_request) == [0, 5_000]
    # a server that counts less is believed too, but not every number
    assert kept_thinking.what_must_stay(the_config, _a_request(5_000, 5_000), 11) == 0
    the_request = _a_request(20_000, 20_000)
    kept_thinking.make_it_fit(the_request, the_config)
    assert _the_kept(the_request) == [20_000, 20_000]
    # another model learns nothing from it
    the_request = _a_request(5_000, 5_000)
    kept_thinking.make_it_fit(the_request, _the_config(the_model="another"))
    assert _the_kept(the_request) == [5_000, 5_000]


def test_an_image_teaches_nothing(the_steps):
    """Its bytes say nothing about its tokens."""
    the_request = _a_request(1_000)
    the_image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 400_000}}
    the_request["messages"].append({"role": "user", "content": [{"type": "text", "text": "look"}, the_image]})
    kept_thinking.what_must_stay(_the_config(), the_request, 5_000)
    assert not kept_thinking._THE_RATIOS
    kept_thinking.make_it_fit(the_request, _the_config())
    assert _the_kept(the_request)[0] == 1_000


def test_other_servers_teach_nothing(the_steps):
    assert kept_thinking.what_must_stay(_the_config(the_type="openai"), _a_request(1_000), 5_000) == 5_000
    assert kept_thinking.what_must_stay(_the_config(), None, 5_000) == 5_000
    assert not kept_thinking._THE_RATIOS


def test_a_callers_thinking_is_refused_in_every_request():
    the_parts = [{"type": "text", "text": "hello"}, {"type": "reasoning", "is_native": True, "reasoning": "x"}]
    for a_try in (
        lambda: LettaRequest(input=the_parts),
        lambda: LettaRequest(messages=[{"role": "user", "content": "hello"}, {"role": "assistant", "content": the_parts}]),
        lambda: CreateBatch(requests=[{"agent_id": "agent-1f0d7d7e-0000-4000-8000-000000000000", "messages": [{"role": "user", "content": the_parts}]}]),
    ):
        with pytest.raises(LettaInvalidArgumentError):
            a_try()
    # an agent file goes through this class
    assert CreateAgent(initial_message_sequence=[{"role": "assistant", "content": the_parts}])


@pytest.mark.parametrize("the_word", ["das Wort ", "слово и ", "λέξη και ", "كلمة ", "言葉です"])
def test_every_script_has_room(the_steps, the_word):
    """An estimate by bytes is too high where a letter has two or three, and must not be far off."""
    the_letters = (the_word * 5_000)[:20_000]
    the_request = {"messages": [{"role": "assistant", "content": "t", "reasoning": the_letters}], "tools": []}
    kept_thinking.make_it_fit(the_request, _the_config(the_window=20_000))
    assert kept_thinking.carries_thinking(the_request)
