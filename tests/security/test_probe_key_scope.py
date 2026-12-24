"""The tool-capability probe binds the server key through the key
binding (a vLLM-typed config gets the vllm server key to the operator's
vllm_api_base), sends no header when the binding refuses or the key is
a placeholder, treats 401/403 as "couldn't tell" (prompt mode, NOT
cached), and never logs the key."""

import logging

import httpx
import pytest
import requests
from pydantic import SecretStr

from letta.llm_api import tool_capability_probe
from letta.llm_api.tool_capability_probe import ToolCapabilityCache
from letta.schemas.llm_config import LLMConfig


def _vllm_config(endpoint="http://localhost:8000/v1"):
    return LLMConfig(
        model="test-model",
        model_endpoint_type="vllm",
        model_endpoint=endpoint,
        context_window=8000,
        tokenizer="t",
    )


@pytest.fixture()
def probe():
    ToolCapabilityCache.reset()
    return ToolCapabilityCache.instance()


@pytest.fixture()
def server_key(monkeypatch):
    from letta.settings import model_settings

    key = "vllm-test-server-key"
    monkeypatch.setattr(model_settings, "vllm_api_key", SecretStr(key))
    monkeypatch.setattr(model_settings, "vllm_api_base", "http://localhost:8000/v1")
    return key


# --- header-capturing fakes ---

class _Resp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload


def _native_payload():
    return {
        "choices": [
            {"message": {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "echo"}}]}}
        ]
    }


# --- the key binding ---

def test_vllm_endpoint_gets_the_auth_header(probe, server_key, monkeypatch):
    """A vLLM-typed config whose endpoint matches vllm_api_base: the
    probe sends Authorization: Bearer <server key>."""
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
        seen["url"] = url
        seen["headers"] = headers
        return _Resp(200, _native_payload())

    monkeypatch.setattr(requests, "post", fake_post)
    assert probe.probe(_vllm_config()) is True
    auth = seen["headers"].get("Authorization", "")
    assert auth == f"Bearer {server_key}"
    # native tool call → cached as native (a second probe hits the cache)
    assert probe.probe(_vllm_config()) is True


def test_openai_typed_config_gets_no_header(probe, server_key, monkeypatch):
    """Only a vLLM-typed endpoint may carry the server key on the probe.
    An OpenAI-typed config whose endpoint IS the operator's
    openai_api_base gets NO Authorization header — even with the server
    key set (the cloud-off posture keeps that key off probe traffic)."""
    from letta.settings import model_settings

    monkeypatch.setattr(model_settings, "openai_api_key", "sk-openai-server-key")
    monkeypatch.setattr(model_settings, "openai_api_base", "https://api.openai.com/v1")
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
        seen["headers"] = headers
        return _Resp(200, {"choices": [{"message": {"role": "assistant"}}]})

    monkeypatch.setattr(requests, "post", fake_post)
    cfg = LLMConfig(
        model="test-model",
        model_endpoint_type="openai",
        model_endpoint="https://api.openai.com/v1",
        context_window=8000,
        tokenizer="t",
    )
    assert probe.probe(cfg) is False
    assert "Authorization" not in seen["headers"]


def test_non_matching_endpoint_gets_no_header(probe, server_key, monkeypatch):
    """A vLLM-typed config whose endpoint is NOT the operator's
    vllm_api_base: the binding refuses → no Authorization header at all
    (and a 200 with no tool calls → prompt mode)."""
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
        seen["headers"] = headers
        return _Resp(200, {"choices": [{"message": {"role": "assistant"}}]})

    monkeypatch.setattr(requests, "post", fake_post)
    assert probe.probe(_vllm_config(endpoint="http://evil.example/v1")) is False
    assert "Authorization" not in seen["headers"]


# --- the 401 path: not cached (but remembered for the TTL window) ---
# This supersedes the immediate-retry semantics: a 401 now sets a 300 s
# auth-unavailable window, so an immediate second probe() answers from
# the window with NO request. Use the module's clock to step past the
# window and verify the retry then really happens.


def test_401_is_not_cached_and_the_next_probe_retries(probe, server_key, monkeypatch):
    """401 = couldn't tell: prompt mode for this call, remembered for
    300 s (no request inside the window); a probe after the window makes
    a fresh HTTP attempt (which now succeeds)."""
    calls = []
    state = {"code": 401}

    def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
        calls.append(headers)
        if state["code"] == 401:
            return _Resp(401, text="unauthorized")
        return _Resp(200, _native_payload())

    now = {"t": 0.0}

    def monotonic():
        return now["t"]

    monkeypatch.setattr(tool_capability_probe.time, "monotonic", monotonic)
    monkeypatch.setattr(requests, "post", fake_post)
    assert probe.probe(_vllm_config()) is False  # this call: prompt mode
    assert probe.probe(_vllm_config()) is False  # inside the window: no request
    assert len(calls) == 1
    state["code"] = 200
    now["t"] = 301.0
    assert probe.probe(_vllm_config()) is True  # the retry actually happened
    assert len(calls) == 2


def test_200_with_tool_call_is_cached_as_native(probe, server_key, monkeypatch):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
        calls.append(1)
        return _Resp(200, _native_payload())

    monkeypatch.setattr(requests, "post", fake_post)
    assert probe.probe(_vllm_config()) is True
    assert probe.probe(_vllm_config()) is True
    assert len(calls) == 1  # one HTTP attempt (success breaks the retry loop); the second probe() is cached


# --- the async path (httpx) ---

@pytest.fixture()
def _event_loop():
    import asyncio

    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


class _AsyncResp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload


def test_async_vllm_endpoint_gets_the_header(probe, server_key, monkeypatch):
    """probe_async binds the same header: a vLLM-typed endpoint gets the
    server key; a native tool call is cached as native."""
    seen = {}

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            seen["headers"] = headers
            return _AsyncResp(200, _native_payload())

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)
    import asyncio

    assert asyncio.run(probe.probe_async(_vllm_config())) is True
    assert seen["headers"].get("Authorization") == f"Bearer {server_key}"


def test_async_401_is_not_cached_and_is_retried(probe, server_key, monkeypatch):
    """An async 401 = couldn't tell: prompt mode for this call, and (per the refusal-window rule)
    remembered for 300 s — no request inside the window; a probe_async
    after the window makes a fresh attempt (now a 200 with a tool call
    → native)."""
    calls = []
    state = {"code": 401}

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            calls.append(headers)
            if state["code"] == 401:
                return _AsyncResp(401, text="unauthorized")
            return _AsyncResp(200, _native_payload())

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)

    now = {"t": 0.0}

    def monotonic():
        return now["t"]

    monkeypatch.setattr(tool_capability_probe.time, "monotonic", monotonic)
    import asyncio

    assert asyncio.run(probe.probe_async(_vllm_config())) is False  # prompt mode, remembered
    assert asyncio.run(probe.probe_async(_vllm_config())) is False  # inside the window: no request
    assert len(calls) == 1
    state["code"] = 200
    now["t"] = 301.0
    assert asyncio.run(probe.probe_async(_vllm_config())) is True  # the retry actually happened
    assert len(calls) == 2
    assert len(calls) == 2  # one attempt per probe_async (auth refusal stops the retry loop)


# --- the key never reaches a log record ---

def test_the_key_string_appears_in_no_log_record(probe, server_key, monkeypatch, caplog):
    def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
        return _Resp(401, text="unauthorized")

    monkeypatch.setattr(requests, "post", fake_post)
    with caplog.at_level(logging.DEBUG, logger="letta.llm_api.tool_capability_probe"):
        probe.probe(_vllm_config())
    for record in caplog.records:
        assert server_key not in record.getMessage(), f"key leaked into log: {record.getMessage()}"
