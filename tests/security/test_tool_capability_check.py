"""The check whether a model makes native tool calls: yes, no, or "couldn't tell".

A real httpx client asks, and the handler below is the model server. The clock is ours, so
nobody waits for a pause. What a turn sees of it is in test_openai_surface_live.py.
"""

import ast
import asyncio
import json
import logging
from functools import partial
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from letta.llm_api import tool_capability_probe, vllm_fields
from letta.llm_api.tool_capability_probe import ToolCapabilityCache, resolve_tool_calling_mode, resolve_tool_calling_mode_async
from letta.schemas.llm_config import LLMConfig, ModelConstraints
from letta.settings import model_settings

ROOT = Path(__file__).resolve().parents[2]
_THE_KEY = "vllm-test-server-key"
_THE_ADDRESS = "http://localhost:8000/v1"


def _a_config(the_type="vllm", the_address=_THE_ADDRESS, the_model="a-model", **some_more):
    return LLMConfig(model=the_model, model_endpoint_type=the_type, model_endpoint=the_address, context_window=8000, **some_more)


def _an_answer(the_finish="stop", **the_message):
    return httpx.Response(200, json={"choices": [{"finish_reason": the_finish, "message": {"role": "assistant", **the_message}}]})


def _a_call():
    return _an_answer("tool_calls", tool_calls=[{"id": "1", "function": {"name": "echo", "arguments": "{}"}}])


def _a_refusal(the_text):
    return httpx.Response(400, json={"error": {"message": the_text}})


class _TheModelServer:
    def __init__(self):
        self.requests, self.answers, self.now = [], [], 1000.0

    def says(self, *the_answers):
        """One for each request, and the last one from then on."""
        self.requests, self.answers = [], list(the_answers)

    async def handle(self, the_request):
        self.requests.append(the_request)
        an_answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return await an_answer() if callable(an_answer) else an_answer


@pytest.fixture
def the_server(monkeypatch):
    the_server = _TheModelServer()
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(the_server.handle)))
    monkeypatch.setattr(tool_capability_probe, "_now", lambda: the_server.now)
    monkeypatch.setattr(model_settings, "vllm_api_base", _THE_ADDRESS)
    monkeypatch.setattr(model_settings, "vllm_api_key", SecretStr(_THE_KEY))
    ToolCapabilityCache.reset()
    vllm_fields.REFUSALS.clear()
    yield the_server
    ToolCapabilityCache.reset()
    vllm_fields.REFUSALS.clear()


def _asks(**the_config):
    return ToolCapabilityCache.instance().supports_native(_a_config(**the_config))


async def _never():
    await asyncio.sleep(3600)


_COULD_NOT_TELL = {
    "loading": httpx.Response(503),
    "not found": httpx.Response(404),
    "too many": httpx.Response(429),
    "elsewhere": httpx.Response(307, headers={"Location": "http://evil.example/v1/chat/completions"}),
    "cut off": _an_answer("length", content=None),
    "a 400 about something else": _a_refusal("Invalid schema for tool \'echo\'"),
    "not JSON": httpx.Response(200, text="<html>"),
    "no choices": httpx.Response(200, json={"choices": []}),
    "broken connection": httpx.Response(200, text=""),
}


@pytest.mark.parametrize("the_case", _COULD_NOT_TELL)
async def test_who_could_not_tell_decides_nothing_for_long(the_server, the_case):
    the_server.says(_COULD_NOT_TELL[the_case], _a_call())
    assert await _asks() is False and len(the_server.requests) == 1
    the_server.now += 59
    assert await _asks() is False and len(the_server.requests) == 1
    the_server.now += 2
    assert await _asks() is True and len(the_server.requests) == 2
    # a redirect isn't followed, so the key stays here
    assert {str(a_request.url) for a_request in the_server.requests} == {f"{_THE_ADDRESS}/chat/completions"}


async def test_a_yes_and_a_no_are_kept_and_grow_old(the_server):
    the_server.says(_a_call())
    assert await _asks() is True
    the_server.says(_an_answer(content="ok"))
    the_server.now += 599
    assert await _asks() is True and not the_server.requests
    # an old yes is still used at once, and two complete answers without a call replace it
    the_server.now += 2
    assert await _asks() is True and not the_server.requests
    await asyncio.sleep(0.05)
    assert len(the_server.requests) == 2 and await _asks() is False
    # and the other way round, after one
    the_server.says(_a_call())
    the_server.now += 601
    assert await _asks() is False
    await asyncio.sleep(0.05)
    assert len(the_server.requests) == 1 and await _asks() is True


@pytest.mark.parametrize("the_second", [_a_call(), _an_answer("length"), httpx.Response(503)])
async def test_one_answer_without_a_call_is_not_a_no(the_server, the_second):
    ToolCapabilityCache.instance().set_cached(_a_config(), True)
    the_server.says(_an_answer(content="ok"), the_second)
    the_server.now += 601
    await _asks()
    await asyncio.sleep(0.05)
    assert len(the_server.requests) == 2 and await _asks() is True


@pytest.mark.parametrize(
    "the_text",
    [
        "registry.ollama.ai/library/a-model does not support tools",
        '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set',
    ],
)
async def test_a_400_that_says_no_is_a_no(the_server, the_text):
    the_server.says(_a_refusal(the_text), _a_call())
    assert await _asks() is False
    the_server.now += 599
    assert await _asks() is False and len(the_server.requests) == 1


async def test_many_turns_wait_for_one_check_and_a_stopped_turn_does_not_stop_it(the_server):
    is_ready = asyncio.Event()

    async def _slowly():
        await is_ready.wait()
        return _a_call()

    the_server.says(_slowly)
    the_first, *the_others = [asyncio.create_task(_asks()) for _ in range(10)]
    await asyncio.sleep(0.05)
    the_first.cancel()
    await asyncio.sleep(0)
    is_ready.set()
    assert await asyncio.gather(*the_others) == [True] * 9 and len(the_server.requests) == 1
    assert the_first.cancelled()


async def test_a_check_has_one_time_limit_for_everything(the_server, monkeypatch):
    monkeypatch.setattr(ToolCapabilityCache, "CHECK_SECONDS", 0.1)

    async def _a_drip():
        async def _pieces():
            while True:
                yield b" "
                await asyncio.sleep(0.01)

        return httpx.Response(200, content=_pieces())

    for an_answer in (_never, _a_drip):
        ToolCapabilityCache.reset()
        the_server.says(an_answer)
        async with asyncio.timeout(2):
            assert await _asks() is False


async def test_the_key_goes_only_where_the_operator_sent_it(the_server, monkeypatch, caplog):
    monkeypatch.setattr(model_settings, "openai_api_key", "sk-openai-server-key")
    the_server.says(httpx.Response(401))
    with caplog.at_level(logging.DEBUG):
        await _asks()
        await _asks(the_address="http://evil.example/v1")
        await _asks(the_type="openai", the_address="https://api.openai.com/v1")
    assert [a_request.headers.get("Authorization") for a_request in the_server.requests] == [f"Bearer {_THE_KEY}", None, None]
    assert _THE_KEY not in caplog.text and "evil.example" in caplog.text


async def test_a_401_pauses_this_key_for_five_minutes(the_server, monkeypatch):
    monkeypatch.setattr(model_settings, "vllm_api_key", None)
    the_server.says(httpx.Response(401))
    await _asks()
    the_server.now += 299
    assert await _asks() is False and len(the_server.requests) == 1
    # another key isn't in this pause
    monkeypatch.setattr(model_settings, "vllm_api_key", SecretStr(_THE_KEY))
    await _asks()
    assert len(the_server.requests) == 2
    the_server.now += 2
    monkeypatch.setattr(model_settings, "vllm_api_key", None)
    await _asks()
    assert len(the_server.requests) == 3


async def test_the_check_sends_what_a_turn_sends_about_thinking(the_server):
    def _the_bodies():
        return [json.loads(a_request.content) for a_request in the_server.requests]

    the_server.says(_a_refusal("chat_template is not supported for Mistral tokenizers."), _a_call())
    assert await _asks(enable_reasoner=False) is True
    assert [a_body.get("chat_template_kwargs") for a_body in _the_bodies()] == [{"enable_thinking": False}, None]
    # the turn knows it from then on
    assert vllm_fields.the_fields_for(_a_config(enable_reasoner=False)) == {}
    the_server.says(_a_call())
    await _asks(the_type="lmstudio", the_address="http://localhost:1234/v1", enable_reasoner=True)
    (a_body,) = _the_bodies()
    assert a_body["chat_template_args"] == {"enable_thinking": True} and "chat_template_kwargs" not in a_body


@pytest.mark.parametrize(
    "an_answer, wanted, the_next",
    [
        (httpx.Response(200, json={"capabilities": ["completion", "tools"]}), True, 1),
        (httpx.Response(200, json={"capabilities": ["completion"]}), False, 1),
        (httpx.Response(200, json={}), False, 2),
        (httpx.Response(500), False, 2),
    ],
)
async def test_ollama_is_asked_for_its_list(the_server, an_answer, wanted, the_next):
    the_server.says(an_answer)
    the_ollama = {"the_type": "ollama", "the_address": "http://localhost:11434/v1"}
    assert await _asks(**the_ollama) is wanted
    the_server.now += 61
    await _asks(**the_ollama)
    assert [str(a_request.url) for a_request in the_server.requests] == ["http://localhost:11434/api/show"] * the_next


async def test_its_memory_has_a_fixed_size(the_server, monkeypatch):
    monkeypatch.setattr(ToolCapabilityCache, "MAX_ENTRIES", 2)
    the_server.says(_a_call())
    for a_model in ("one", "two", "three"):
        await _asks(the_model=a_model)
    the_cache = ToolCapabilityCache.instance()
    assert [the_cache.get_cached(_a_config(the_model=a_model)) for a_model in ("one", "two", "three")] == [None, True, True]


async def test_a_turn_keeps_its_mode_and_the_operator_wins(the_server):
    the_server.says(_a_call())
    the_config = _a_config(constraints=ModelConstraints(tool_calling_mode="auto"))
    assert await resolve_tool_calling_mode_async(the_config) == "native"
    ToolCapabilityCache.instance().set_cached(the_config, False)
    assert await resolve_tool_calling_mode_async(the_config) == resolve_tool_calling_mode(the_config) == "native"
    the_config.tool_calling_mode = "prompt"
    assert await resolve_tool_calling_mode_async(the_config) == resolve_tool_calling_mode(the_config) == "prompt"
    assert len(the_server.requests) == 1


def test_who_did_not_ask_gets_prompt_mode_and_a_line_in_the_log(the_server, monkeypatch):
    the_errors = []
    monkeypatch.setattr(tool_capability_probe.logger, "error", the_errors.append)
    assert resolve_tool_calling_mode(_a_config()) == "prompt" and len(the_errors) == 1 and not the_server.requests


def test_everybody_prepares_a_request_through_the_client():
    """prepare_request_data asks first. build_request_data belongs to the clients themselves."""
    the_direct_calls = [
        f"{a_file.relative_to(ROOT)}:{a_node.lineno}"
        for a_file in (ROOT / "letta").rglob("*.py")
        if not a_file.match("letta/llm_api/*_client*.py")
        for a_node in ast.walk(ast.parse(a_file.read_text()))
        if isinstance(a_node, ast.Attribute) and a_node.attr == "build_request_data"
    ]
    assert the_direct_calls == []
